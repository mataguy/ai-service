"""
AI-сервис для музыкальных рекомендаций.
Интегрируется с Navidrome через Subsonic API.
"""

from datetime import datetime
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from .analyzer import AudioAnalyzer
from .recommender import PlaylistRecommender
from .navidrome_client import NavidromeClient

app = FastAPI(
    title="AI Music Service",
    description="ИИ-модуль анализа музыки и генерации плейлистов",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = AudioAnalyzer()
recommender = PlaylistRecommender()


# ─── Схемы ────────────────────────────────────────────────────────────────────

class MoodRequest(BaseModel):
    text: str
    limit: int = 20

class PlaylistRequest(BaseModel):
    mood: str
    context: Optional[str] = None
    limit: int = 20
    user_id: Optional[str] = None

class CreatePlaylistRequest(BaseModel):
    text: str               # «грустная музыка для вечера»
    limit: int = 20
    name: Optional[str] = None  # если None — генерируется автоматически

class AudioFeatures(BaseModel):
    tempo: float
    key: str
    energy: float
    valence: float
    danceability: float
    loudness: float
    duration_seconds: float
    mood_label: str


# ─── Эндпоинты ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Проверка работоспособности сервиса."""
    return {"status": "ok", "service": "ai-music-service"}


@app.post("/analyze", response_model=AudioFeatures)
async def analyze_audio(file: UploadFile = File(...)):
    """Анализирует аудиофайл и возвращает акустические признаки."""
    if not file.filename.lower().endswith((".mp3", ".flac", ".ogg", ".wav")):
        raise HTTPException(400, "Поддерживаются форматы: mp3, flac, ogg, wav")
    audio_bytes = await file.read()
    features = analyzer.extract(audio_bytes, file.filename)
    return features


@app.post("/playlist")
async def generate_playlist(req: PlaylistRequest):
    """Генерирует плейлист на основе настроения и контекста."""
    tracks = await recommender.by_mood(
        mood=req.mood,
        context=req.context,
        limit=req.limit,
        user_id=req.user_id,
    )
    return {"mood": req.mood, "context": req.context, "tracks": tracks, "count": len(tracks)}


@app.post("/mood")
async def natural_language_playlist(req: MoodRequest):
    """Принимает текстовый запрос и возвращает плейлист."""
    tracks = await recommender.by_text(text=req.text, limit=req.limit)
    return {"query": req.text, "tracks": tracks, "count": len(tracks)}


@app.post("/create-playlist")
async def create_playlist_in_navidrome(req: CreatePlaylistRequest):
    """
    Полный AI-pipeline — создаёт плейлист прямо в Navidrome:
    1. LLM определяет настроение из текста
    2. ChromaDB подбирает подходящие треки
    3. Плейлист появляется в приложении Navidrome
    """
    # Шаг 1: LLM определяет настроение
    params = await recommender._llm_parse_query(req.text)
    mood    = params.get("mood", "calm")
    context = params.get("context")

    # Шаг 2: подбираем треки
    tracks = await recommender.by_mood(
        mood=mood, context=context, limit=req.limit, user_id=None
    )
    if not tracks:
        raise HTTPException(404, "Треки не найдены. Синхронизируй библиотеку через /library/sync")

    # Шаг 3: название плейлиста
    timestamp     = datetime.now().strftime("%d.%m %H:%M")
    playlist_name = req.name or f"AI: {req.text} [{timestamp}]"

    # Шаг 4: создаём в Navidrome
    client   = NavidromeClient()
    song_ids = [t["id"] for t in tracks if "id" in t]

    try:
        playlist = await client.create_playlist(playlist_name, song_ids)
    except Exception as e:
        raise HTTPException(500, f"Не удалось создать плейлист в Navidrome: {e}")

    return {
        "success": True,
        "playlist_name": playlist_name,
        "mood_detected": mood,
        "context_detected": context,
        "tracks_count": len(song_ids),
        "tracks": tracks,
        "navidrome_playlist_id": playlist.get("id"),
        "message": f"✅ Плейлист «{playlist_name}» создан в Navidrome!",
    }


@app.get("/library/sync")
async def sync_library():
    """Синхронизирует библиотеку из Navidrome → ChromaDB (базовые метаданные)."""
    client = NavidromeClient()
    songs  = await client.get_all_songs()
    indexed = await recommender.index_library(songs)
    return {"indexed": indexed, "total": len(songs)}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
