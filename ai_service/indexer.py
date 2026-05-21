"""
Скрипт полной индексации библиотеки с анализом текстов песен.
Для каждого трека:
  1. Скачивает аудио из Navidrome
  2. Анализирует звук через librosa (BPM, тональность, energy, valence...)
  3. Ищет текст песни через Genius API
  4. Анализирует эмоции текста через LLM (Ollama/Anthropic)
  5. Сохраняет объединённый вектор в ChromaDB

Запуск:
  docker exec -it ai-music-service python -m ai_service.indexer
"""

import asyncio
import io
import os
import sys
import numpy as np
import httpx

try:
    import librosa
    LIBROSA_OK = True
except ImportError:
    LIBROSA_OK = False

try:
    import chromadb
except ImportError:
    print("❌ chromadb не установлен")
    sys.exit(1)

from .navidrome_client import NavidromeClient
from .lyrics_analyzer import fetch_lyrics, analyze_lyrics_emotion, build_combined_vector

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MOOD_MAP  = {
    (True,  True):  "energetic",
    (True,  False): "calm",
    (False, True):  "angry",
    (False, False): "sad",
}
EMOTION_TO_MOOD = {
    "joy": "happy", "sadness": "sad", "anger": "angry",
    "fear": "sad",  "love": "romantic", "nostalgia": "sad",
    "motivation": "energetic", "calm": "calm",
}


def analyze_audio_bytes(audio_bytes: bytes) -> dict:
    if not LIBROSA_OK:
        return {"tempo": 120.0, "key": "C", "energy": 0.5, "valence": 0.5,
                "danceability": 0.5, "loudness": -10.0, "brightness": 0.5, "mood_label": "calm"}
    try:
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050, mono=True, duration=60)
    except Exception:
        return {"tempo": 120.0, "key": "C", "energy": 0.5, "valence": 0.5,
                "danceability": 0.5, "loudness": -10.0, "brightness": 0.5, "mood_label": "calm"}

    tempo, _       = librosa.beat.beat_track(y=y, sr=sr)
    y_harm, _      = librosa.effects.hpss(y)
    chroma         = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    key_idx        = int(np.argmax(np.mean(chroma, axis=1)))
    rms            = librosa.feature.rms(y=y)
    loudness       = float(np.round(librosa.amplitude_to_db(rms).mean(), 1))
    energy         = float(np.clip(rms.mean() * 20, 0.0, 1.0))
    major_profile  = np.array([1,0,1,0,1,1,0,1,0,1,0,1], dtype=float)
    minor_profile  = np.array([1,0,1,1,0,1,0,1,1,0,1,0], dtype=float)
    chroma_mean    = np.roll(np.mean(chroma, axis=1), -key_idx)
    major_sim      = float(np.corrcoef(chroma_mean, major_profile)[0, 1])
    minor_sim      = float(np.corrcoef(chroma_mean, minor_profile)[0, 1])
    valence        = float(np.clip((major_sim - minor_sim + 1) / 2, 0.0, 1.0))
    onset_strength = librosa.onset.onset_strength(y=y, sr=sr)
    danceability   = float(np.clip(np.std(onset_strength) / 10, 0.0, 1.0))
    spec_centroid  = librosa.feature.spectral_centroid(y=y, sr=sr)
    brightness     = float(np.clip(spec_centroid.mean() / 4000, 0.0, 1.0))

    return {
        "tempo": float(np.round(tempo, 1)), "key": KEY_NAMES[key_idx],
        "energy": round(energy, 3), "valence": round(valence, 3),
        "danceability": round(danceability, 3), "loudness": loudness,
        "brightness": round(brightness, 3),
        "mood_label": MOOD_MAP[(valence > 0.5, energy > 0.5)],
    }


async def run_indexer():
    print("🎵 Индексация с анализом текстов песен...\n")

    chroma     = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma.get_or_create_collection("tracks", metadata={"hnsw:space": "cosine"})

    nav = NavidromeClient()
    print("📡 Получаем треки из Navidrome...")
    try:
        songs = await nav.get_all_songs()
    except Exception as e:
        print(f"❌ Ошибка: {e}"); return

    print(f"✅ Найдено: {len(songs)}\n")
    if not songs:
        print("⚠️  Библиотека пустая."); return

    existing = set(collection.get()["ids"])
    to_index = [s for s in songs if str(s.get("id")) not in existing]
    print(f"📊 В индексе: {len(existing)} | Добавить: {len(to_index)}\n")

    ok = failed = lyrics_found = 0

    async with httpx.AsyncClient(timeout=60) as http:
        for i, song in enumerate(to_index, 1):
            song_id = str(song.get("id"))
            raw_title = song.get("title", "Unknown")
            raw_artist = song.get("artist", "")

            if not raw_artist or raw_artist == "[Unknown Artist]":
                if " - " in raw_title:
                    parts  = raw_title.split(" - ", 1)
                    artist = parts[0].strip()
                    title  = parts[1].strip()
                else:
                    artist = "Unknown Artist"
                    title  = raw_title
            else:
                artist = raw_artist
                title  = raw_title
            print(f"[{i}/{len(to_index)}] {artist} — {title}")

            # 1. Аудио-анализ
            try:
                url  = await nav.stream_url(song_id, max_bitrate=128)
                resp = await http.get(url)
                resp.raise_for_status()
                audio = analyze_audio_bytes(resp.content)
            except Exception as e:
                print(f"     ❌ {e}"); failed += 1; continue

            print(f"     🎼 audio  → {audio['mood_label']:10} BPM:{audio['tempo']:5.0f} "
                  f"val:{audio['valence']:.2f} nrg:{audio['energy']:.2f}")

            # 2. Поиск и анализ текста
            lyrics         = await fetch_lyrics(title, artist)
            lyrics_emotion = None
            if lyrics:
                lyrics_found  += 1
                lyrics_emotion = await analyze_lyrics_emotion(lyrics, title, artist)
                print(f"     📝 lyrics → {lyrics_emotion['primary_emotion']:10} "
                      f"val:{lyrics_emotion['valence']:.2f} "
                      f"dark:{lyrics_emotion['darkness']:.2f} "
                      f"aggr:{lyrics_emotion['aggression']:.2f}")
            else:
                print(f"     📝 lyrics → не найдено")

            # 3. Объединённый вектор
            vector     = build_combined_vector(audio, lyrics_emotion)
            final_mood = (EMOTION_TO_MOOD.get(lyrics_emotion["primary_emotion"], audio["mood_label"])
                          if lyrics_emotion else audio["mood_label"])

            # 4. Сохраняем
            collection.upsert(
                ids=[song_id],
                embeddings=[vector],
                metadatas=[{
                    "title": title, "artist": artist,
                    "album": song.get("album", ""), "duration": song.get("duration", 0),
                    "genre": song.get("genre", ""), "year": song.get("year", 0),
                    "mood_label": final_mood,
                    "tempo": audio["tempo"],
                    "valence_audio": audio["valence"], "energy": audio["energy"],
                    "valence_lyrics": lyrics_emotion["valence"] if lyrics_emotion else 0.5,
                    "primary_emotion": lyrics_emotion["primary_emotion"] if lyrics_emotion else "unknown",
                    "darkness": lyrics_emotion["darkness"] if lyrics_emotion else 0.0,
                    "themes": ", ".join(lyrics_emotion["themes"]) if lyrics_emotion else "",
                    "has_lyrics": lyrics_emotion is not None,
                }],
                documents=[f"{title} {artist} {final_mood} "
                           + (lyrics_emotion["primary_emotion"] if lyrics_emotion else "")],
            )
            ok += 1

    print(f"\n{'='*50}")
    print(f"✅ Проанализировано:  {ok}")
    print(f"📝 С текстами:       {lyrics_found}")
    print(f"❌ Ошибок:           {failed}")
    print(f"📦 Всего в индексе:  {collection.count()}")
    print(f"{'='*50}")
    print("\n🎉 Теперь система понимает смысл текстов!")


if __name__ == "__main__":
    asyncio.run(run_indexer())
