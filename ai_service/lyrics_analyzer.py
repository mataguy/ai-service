"""
Модуль анализа текстов песен.
1. Ищет текст через Genius API
2. Анализирует эмоции через LLM (Ollama или Anthropic)
3. Возвращает числовой вектор для ChromaDB
"""

import os
import json
import re
import httpx


GENIUS_TOKEN = os.getenv("GENIUS_TOKEN", "")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")


# ─── Получение текста ─────────────────────────────────────────────────────────

async def fetch_lyrics(title: str, artist: str) -> str | None:
    query = f"{artist} {title}"
    headers = {"Authorization": f"Bearer {GENIUS_TOKEN}"}

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            # Ищем трек
            resp = await client.get(
                "https://api.genius.com/search",
                params={"q": query},
                headers=headers,
            )
            print(f"     🔍 Genius: '{query}' → статус {resp.status_code}")
            hits = resp.json().get("response", {}).get("hits", [])
            print(f"     🔍 Результатов: {len(hits)}")
            if not hits:
                return None

            # Берём описание трека из API (без HTML-парсинга)
            song = hits[0]["result"]
            song_id = song["id"]
            print(f"     🔍 Трек: {song.get('full_title')} | id={song_id}")

            # Запрашиваем детали трека
            detail = await client.get(
                f"https://api.genius.com/songs/{song_id}",
                params={"text_format": "plain"},
                headers=headers,
            )
            data = detail.json().get("response", {}).get("song", {})

            # Genius API отдаёт описание, но не полный текст — берём snippet
            snippet = data.get("snippet", "")
            description = data.get("description", {}).get("plain", "")
            
            # Собираем что есть
            text = ""
            if description and len(description) > 50:
                text = description
            elif snippet:
                text = snippet

            if text:
                print(f"     ✅ Получен текст ({len(text)} символов)")
                return text[:3000]
            
            # Fallback: используем название + исполнителя как контекст для LLM
            fallback = f"{song.get('artist_names', artist)} - {song.get('title', title)}"
            print(f"     ⚠️  Текст не получен, используем метаданные: {fallback}")
            return fallback

    except Exception as e:
        print(f"     ❌ Ошибка: {e}")
        return None


def _parse_lyrics_from_html(html: str) -> str | None:
    """Извлекает текст песни из HTML-страницы Genius."""
    # Genius хранит текст в data-lyrics-container
    containers = re.findall(
        r'data-lyrics-container="true"[^>]*>(.*?)</div>',
        html, re.DOTALL
    )
    if not containers:
        return None

    text = " ".join(containers)
    # Убираем HTML-теги
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\[.*?\]", "", text)   # убираем [Verse 1], [Chorus] и т.д.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:3000]  # ограничиваем длину для LLM


# ─── Анализ эмоций через LLM ──────────────────────────────────────────────────

async def analyze_lyrics_emotion(lyrics: str, title: str, artist: str) -> dict:
    """
    Отправляет текст в LLM и получает эмоциональный анализ.
    Возвращает словарь с числовыми признаками.
    """
    prompt = f"""Проанализируй текст песни "{title}" исполнителя {artist}.

ТЕКСТ:
{lyrics[:2000]}

Верни ТОЛЬКО JSON без markdown:
{{
  "valence": 0.0,        // от 0 (очень грустно/негативно) до 1 (очень радостно/позитивно)
  "aggression": 0.0,     // от 0 (спокойно) до 1 (агрессивно/злобно)
  "romanticism": 0.0,    // от 0 (нет) до 1 (очень романтично)
  "energy_text": 0.0,    // от 0 (медленно/меланхолично) до 1 (активно/бодро)
  "darkness": 0.0,       // от 0 (светло) до 1 (мрачно/тёмно)
  "primary_emotion": "", // одно слово: joy/sadness/anger/fear/love/nostalgia/motivation/calm
  "themes": []           // 2-3 темы: ["разлука", "одиночество"] и т.д.
}}"""

    try:
        provider = os.getenv("LLM_PROVIDER", "ollama")
        if provider == "ollama":
            result = await _ollama_analyze(prompt)
        else:
            result = await _anthropic_analyze(prompt)
        return _validate_emotion(result)
    except Exception:
        return _neutral_emotion()


async def _ollama_analyze(prompt: str) -> dict:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
            },
        )
    data = resp.json()
    return json.loads(data.get("response", "{}"))


async def _anthropic_analyze(prompt: str) -> dict:
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return _neutral_emotion()
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 300,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
    data = resp.json()
    if "content" not in data:
        return _neutral_emotion()
    return json.loads(data["content"][0]["text"].strip())


def _validate_emotion(raw: dict) -> dict:
    """Проверяет и нормализует результат от LLM."""
    def clamp(v, default=0.5):
        try:
            return max(0.0, min(1.0, float(v)))
        except Exception:
            return default

    valid_emotions = {"joy", "sadness", "anger", "fear", "love",
                      "nostalgia", "motivation", "calm"}
    emotion = raw.get("primary_emotion", "calm")
    if emotion not in valid_emotions:
        emotion = "calm"

    return {
        "valence":       clamp(raw.get("valence", 0.5)),
        "aggression":    clamp(raw.get("aggression", 0.0)),
        "romanticism":   clamp(raw.get("romanticism", 0.0)),
        "energy_text":   clamp(raw.get("energy_text", 0.5)),
        "darkness":      clamp(raw.get("darkness", 0.0)),
        "primary_emotion": emotion,
        "themes":        raw.get("themes", []),
    }


def _neutral_emotion() -> dict:
    return {
        "valence": 0.5, "aggression": 0.0, "romanticism": 0.0,
        "energy_text": 0.5, "darkness": 0.0,
        "primary_emotion": "calm", "themes": [],
    }


# ─── Объединённый вектор ──────────────────────────────────────────────────────

def build_combined_vector(audio: dict, lyrics_emotion: dict | None) -> list[float]:
    """
    Объединяет акустические признаки (librosa) и текстовые (LLM).
    Итоговый 10-мерный вектор для ChromaDB.

    Размерность:
    [0] tempo_norm       — нормализованный темп
    [1] energy_audio     — энергетика из аудио
    [2] valence_audio    — валентность из аудио (мажор/минор)
    [3] danceability     — танцевальность
    [4] brightness       — спектральная яркость
    [5] loudness_norm    — нормализованная громкость
    [6] valence_lyrics   — валентность из текста (LLM) ← НОВОЕ
    [7] darkness         — мрачность текста (LLM)      ← НОВОЕ
    [8] aggression       — агрессия текста (LLM)       ← НОВОЕ
    [9] energy_text      — энергетика текста (LLM)     ← НОВОЕ
    """
    import numpy as np

    # Акустические признаки
    v = [
        min(audio.get("tempo", 120) / 200, 1.0),
        audio.get("energy", 0.5),
        audio.get("valence", 0.5),
        audio.get("danceability", 0.5),
        audio.get("brightness", 0.5),
        float(np.clip((audio.get("loudness", -10) + 60) / 60, 0.0, 1.0)),
    ]

    # Текстовые признаки
    if lyrics_emotion:
        v += [
            lyrics_emotion.get("valence", 0.5),
            lyrics_emotion.get("darkness", 0.0),
            lyrics_emotion.get("aggression", 0.0),
            lyrics_emotion.get("energy_text", 0.5),
        ]
    else:
        # Если текст не найден — дублируем аудио-признаки
        v += [audio.get("valence", 0.5), 0.0, 0.0, audio.get("energy", 0.5)]

    return v
