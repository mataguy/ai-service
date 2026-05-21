"""
Рекомендательный модуль.
Хранит эмбеддинги треков в ChromaDB, генерирует плейлисты через LLM.
"""

import os
import json
from typing import Optional
import httpx

try:
    import chromadb
    from chromadb.utils import embedding_functions
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

from .analyzer import AudioAnalyzer

# Маппинг настроений на акустические диапазоны признаков
MOOD_PARAMS = {
    "happy":     {"valence": (0.6, 1.0), "energy": (0.5, 1.0)},
    "sad":       {"valence": (0.0, 0.4), "energy": (0.0, 0.5)},
    "energetic": {"valence": (0.4, 1.0), "energy": (0.7, 1.0)},
    "calm":      {"valence": (0.4, 1.0), "energy": (0.0, 0.4)},
    "angry":     {"valence": (0.0, 0.4), "energy": (0.7, 1.0)},
    "focused":   {"valence": (0.3, 0.7), "energy": (0.3, 0.6)},
    "romantic":  {"valence": (0.5, 1.0), "energy": (0.2, 0.6)},
}

CONTEXT_TEMPO = {
    "workout": (120, 180),
    "study":   (60, 120),
    "sleep":   (40, 80),
    "party":   (120, 160),
}


class PlaylistRecommender:
    """
    Управляет индексом треков и генерирует рекомендации.
    """

    def __init__(self):
        self.analyzer = AudioAnalyzer()
        self._init_chroma()

    def _init_chroma(self):
        if not CHROMA_AVAILABLE:
            self.collection = None
            return
        import shutil, os
    # Ядерный вариант: всегда чистая коллекция при старте
        db_path = "./chroma_db"
        client = chromadb.PersistentClient(path=db_path)
        try:
            client.delete_collection("tracks")
        except Exception:
            pass
        self.collection = client.create_collection(
            name="tracks",
            metadata={"hnsw:space": "cosine"},
        )
    # ── Индексация ─────────────────────────────────────────────────────────────

    async def index_library(self, songs: list[dict]) -> int:
        """
        Принимает список треков из Navidrome (метаданные),
        создаёт числовые векторы признаков и сохраняет в ChromaDB.
        """
        if not CHROMA_AVAILABLE:
            return 0

        ids, embeddings, metadatas, documents = [], [], [], []

        for song in songs:
            song_id = str(song.get("id"))
            # Используем уже хранящиеся в Navidrome метаданные как признаки
            # (для полноценной системы — скачиваем файл и запускаем analyzer)
            vector = self._metadata_to_vector(song)
            ids.append(song_id)
            embeddings.append(vector)
            metadatas.append({
                "title": song.get("title", ""),
                "artist": song.get("artist", ""),
                "album": song.get("album", ""),
                "duration": song.get("duration", 0),
                "genre": song.get("genre", ""),
                "year": song.get("year", 0),
            })
            documents.append(f"{song.get('title', '')} {song.get('artist', '')}")

        # Upsert батчами по 100
        for i in range(0, len(ids), 100):
            self.collection.upsert(
                ids=ids[i:i+100],
                embeddings=embeddings[i:i+100],
                metadatas=metadatas[i:i+100],
                documents=documents[i:i+100],
            )
        return len(ids)

    @staticmethod
    def _metadata_to_vector(song: dict) -> list[float]:
        """
        Преобразует метаданные Navidrome в 8-мерный вектор признаков.
        В продакшне замените на librosa-вектор после анализа файла.
        """
        # Нормализуем известные поля; неизвестные → 0.5
        duration = min(song.get("duration", 210) / 600, 1.0)
        year_norm = (song.get("year", 2000) - 1950) / 75
        bpm_norm  = min(song.get("bpm", 120) / 200, 1.0)
        # Остальные признаки пока нулевые (заполнятся после /analyze)
        return [duration, year_norm, bpm_norm, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]

    # ── Рекомендации ──────────────────────────────────────────────────────────

    async def by_mood(
        self,
        mood: str,
        context: Optional[str],
        limit: int,
        user_id: Optional[str],
    ) -> list[dict]:
        """Подбирает треки по настроению + контексту."""
        params = MOOD_PARAMS.get(mood, MOOD_PARAMS["calm"])

        # Запрос к ChromaDB — ищем ближайшие векторы к центру диапазона
        if self.collection:
            valence_center = sum(params["valence"]) / 2
            energy_center  = sum(params["energy"])  / 2
            MOOD_VECTORS = {
                "happy":     [0.6, 0.7, 0.8, 0.7, 0.6, 0.6, 0.8, 0.0, 0.0, 0.7],
                "sad":       [0.4, 0.3, 0.2, 0.2, 0.3, 0.4, 0.1, 0.7, 0.0, 0.2],
                "energetic": [0.8, 0.9, 0.6, 0.8, 0.7, 0.7, 0.6, 0.3, 0.4, 0.9],
                "calm":      [0.3, 0.2, 0.6, 0.3, 0.4, 0.3, 0.6, 0.2, 0.0, 0.2],
                "angry":     [0.7, 0.9, 0.3, 0.5, 0.8, 0.7, 0.2, 0.9, 0.9, 0.9],
                "focused":   [0.5, 0.4, 0.5, 0.4, 0.5, 0.5, 0.5, 0.2, 0.1, 0.4],
                "romantic":  [0.4, 0.4, 0.7, 0.5, 0.5, 0.4, 0.8, 0.1, 0.0, 0.4],
            }
            query_vec = MOOD_VECTORS.get(mood, [0.5]*10)
            results = self.collection.query(
                query_embeddings=[query_vec],
                n_results=min(limit, self.collection.count() or 1),
            )
            tracks = [
                {"id": id_, **meta}
                for id_, meta in zip(
                    results["ids"][0], results["metadatas"][0]
                )
            ]
        else:
            tracks = self._demo_tracks(limit)

        # Фильтрация по контексту (темп)
        if context and context in CONTEXT_TEMPO:
            bpm_min, bpm_max = CONTEXT_TEMPO[context]
            tracks = [
                t for t in tracks
                if bpm_min <= t.get("bpm", 120) <= bpm_max
            ] or tracks  # если никто не прошёл фильтр — возвращаем всё

        return tracks[:limit]

    async def by_text(self, text: str, limit: int) -> list[dict]:
        """
        Интерпретирует свободный текстовый запрос через LLM,
        затем вызывает by_mood() с извлечёнными параметрами.
        """
        params = await self._llm_parse_query(text)
        return await self.by_mood(
            mood=params.get("mood", "calm"),
            context=params.get("context"),
            limit=limit,
            user_id=None,
        )

    # ── LLM-интеграция ────────────────────────────────────────────────────────

    async def _llm_parse_query(self, text: str) -> dict:
        """
        Отправляет запрос в Anthropic API, получает JSON с mood + context.
        Переменная окружения: ANTHROPIC_API_KEY
        """
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            # Fallback: простой маппинг по ключевым словам
            return self._keyword_mood(text)

        prompt = f"""Ты — модуль музыкального сервиса. 
Пользователь написал: "{text}"

Верни ТОЛЬКО JSON (без markdown) с полями:
- mood: одно из [happy, sad, energetic, calm, angry, focused, romantic]
- context: одно из [workout, study, sleep, party] или null

Пример: {{"mood": "calm", "context": "study"}}"""

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
        data = resp.json()
        if "content" not in data:
            return self._keyword_mood(text)
        raw = data["content"][0]["text"].strip()
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, KeyError):
            return self._keyword_mood(text)

    @staticmethod
    def _keyword_mood(text: str) -> dict:
        """Простой fallback без LLM."""
        text = text.lower()
        if any(w in text for w in ["бег", "трени", "спорт", "workout"]):
            return {"mood": "energetic", "context": "workout"}
        if any(w in text for w in ["учёб", "работ", "конц", "study"]):
            return {"mood": "focused", "context": "study"}
        if any(w in text for w in ["грустн", "sad", "плохо"]):
            return {"mood": "sad", "context": None}
        if any(w in text for w in ["весел", "party", "вечеринк"]):
            return {"mood": "happy", "context": "party"}
        if any(w in text for w in ["сон", "sleep", "ночь", "релакс"]):
            return {"mood": "calm", "context": "sleep"}
        return {"mood": "calm", "context": None}

    @staticmethod
    def _demo_tracks(limit: int) -> list[dict]:
        """Демо-данные для тестирования без ChromaDB."""
        demos = [
            {"id": "1", "title": "Bohemian Rhapsody", "artist": "Queen",    "genre": "Rock",  "duration": 354},
            {"id": "2", "title": "Blinding Lights",   "artist": "The Weeknd","genre": "Pop",   "duration": 200},
            {"id": "3", "title": "Lose Yourself",     "artist": "Eminem",    "genre": "Hip-Hop","duration": 326},
            {"id": "4", "title": "Clair de Lune",     "artist": "Debussy",   "genre": "Classical","duration": 285},
            {"id": "5", "title": "Numb",              "artist": "Linkin Park","genre": "Rock", "duration": 187},
        ]
        return demos[:limit]
