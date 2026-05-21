"""
Клиент для Navidrome через OpenSubsonic API.
Документация: https://opensubsonic.netlify.app/
"""

import hashlib
import random
import string
import os
from typing import Optional
import httpx


def _make_token(password: str) -> tuple[str, str]:
    """Генерирует salt + md5(password + salt) для Subsonic-аутентификации."""
    salt = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    token = hashlib.md5((password + salt).encode()).hexdigest()
    return token, salt


class NavidromeClient:
    """
    Обёртка над Subsonic-совместимым API Navidrome.
    Переменные окружения:
        NAVIDROME_URL      — http://localhost:4533
        NAVIDROME_USER     — admin
        NAVIDROME_PASSWORD — secret
    """

    def __init__(self):
        self.base_url = os.getenv("NAVIDROME_URL", "http://localhost:4533")
        self.user = os.getenv("NAVIDROME_USER", "admin")
        self.password = os.getenv("NAVIDROME_PASSWORD", "admin")
        self.client_name = "ai-music-service"
        self.api_version = "1.16.1"

    def _auth_params(self) -> dict:
        token, salt = _make_token(self.password)
        return {
            "u": self.user,
            "t": token,
            "s": salt,
            "v": self.api_version,
            "c": self.client_name,
            "f": "json",
        }

    async def _get(self, endpoint: str, extra: Optional[dict] = None) -> dict:
        params = {**self._auth_params(), **(extra or {})}
        url = f"{self.base_url}/rest/{endpoint}"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        subsonic = data.get("subsonic-response", {})
        if subsonic.get("status") != "ok":
            raise RuntimeError(f"Navidrome error: {subsonic.get('error')}")
        return subsonic

    # ── Методы ────────────────────────────────────────────────────────────────

    async def get_all_songs(self, size: int = 500) -> list[dict]:
        """Возвращает все треки из библиотеки."""
        result = []
        offset = 0
        while True:
            data = await self._get("search3", {
                "query": "",
                "songCount": size,
                "songOffset": offset,
                "albumCount": 0,
                "artistCount": 0,
            })
            songs = data.get("searchResult3", {}).get("song", [])
            if not songs:
                break
            result.extend(songs)
            offset += len(songs)
            if len(songs) < size:
                break
        return result

    async def get_song(self, song_id: str) -> dict:
        """Возвращает метаданные одного трека."""
        data = await self._get("getSong", {"id": song_id})
        return data["song"]

    async def stream_url(self, song_id: str, max_bitrate: int = 320) -> str:
        """Формирует URL для потоковой передачи трека."""
        params = {**self._auth_params(), "id": song_id, "maxBitRate": max_bitrate}
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{self.base_url}/rest/stream?{query}"

    async def create_playlist(self, name: str, song_ids: list[str]) -> dict:
        """Создаёт плейлист в Navidrome из списка ID треков."""
        data = await self._get("createPlaylist", {
            "name": name,
            "songId": song_ids,   # httpx передаёт список как repeated params
        })
        return data.get("playlist", {})

    async def get_user_history(self, user_id: str, count: int = 50) -> list[dict]:
        """Возвращает недавно прослушанные треки пользователя."""
        data = await self._get("getNowPlaying")
        # В Navidrome getNowPlaying возвращает активные сессии;
        # для истории используем getAlbumList2 с type=recent
        data = await self._get("getAlbumList2", {"type": "recent", "size": count})
        return data.get("albumList2", {}).get("album", [])
