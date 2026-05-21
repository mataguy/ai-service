"""
Модуль акустического анализа треков.
Использует librosa для извлечения признаков из аудиофайла.
"""

import io
import tempfile
import os
import numpy as np

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


# Маппинг числовых значений на эмоциональный ярлык (модель Russell Circumplex)
# valence (грусть↔радость) × energy (тихо↔громко/быстро)
MOOD_MAP = {
    (True,  True):  "energetic",   # высокая валентность + высокая энергия
    (True,  False): "calm",        # высокая валентность + низкая энергия
    (False, True):  "angry",       # низкая валентность + высокая энергия
    (False, False): "sad",         # низкая валентность + низкая энергия
}

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class AudioAnalyzer:
    """Извлекает акустические признаки из аудиофайла."""

    def extract(self, audio_bytes: bytes, filename: str) -> dict:
        """
        Принимает байты аудиофайла, возвращает словарь признаков.
        Если librosa не установлен — возвращает демо-значения.
        """
        if not LIBROSA_AVAILABLE:
            return self._demo_features(filename)

        # Сохраняем во временный файл (librosa не умеет читать из bytes напрямую)
        suffix = os.path.splitext(filename)[1] or ".mp3"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            y, sr = librosa.load(tmp_path, sr=22050, mono=True)
            return self._analyze(y, sr)
        finally:
            os.unlink(tmp_path)

    def _analyze(self, y: np.ndarray, sr: int) -> dict:
        """Вычисляет все признаки из waveform."""

        # Темп (BPM)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(np.round(tempo, 1))

        # Тональность (через chroma + hpss)
        y_harm, _ = librosa.effects.hpss(y)
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
        key_idx = int(np.argmax(np.mean(chroma, axis=1)))
        key = KEY_NAMES[key_idx]

        # Громкость (RMS → dBFS)
        rms = librosa.feature.rms(y=y)
        loudness = float(np.round(librosa.amplitude_to_db(rms).mean(), 1))

        # Энергетика (нормализованный RMS)
        energy = float(np.clip(rms.mean() * 20, 0.0, 1.0))

        # Валентность — аппроксимация через соотношение мажор/минор хроматики
        # (упрощённая модель; для продакшна используют обученный классификатор)
        major_profile = np.array([1,0,1,0,1,1,0,1,0,1,0,1], dtype=float)
        minor_profile = np.array([1,0,1,1,0,1,0,1,1,0,1,0], dtype=float)
        chroma_mean = np.roll(np.mean(chroma, axis=1), -key_idx)
        major_sim = float(np.corrcoef(chroma_mean, major_profile)[0, 1])
        minor_sim = float(np.corrcoef(chroma_mean, minor_profile)[0, 1])
        valence = float(np.clip((major_sim - minor_sim + 1) / 2, 0.0, 1.0))

        # Танцевальность — через стабильность ритма
        onset_strength = librosa.onset.onset_strength(y=y, sr=sr)
        danceability = float(np.clip(np.std(onset_strength) / 10, 0.0, 1.0))

        # Длительность
        duration = float(np.round(len(y) / sr, 1))

        # Эмоциональный ярлык
        mood_label = MOOD_MAP[(valence > 0.5, energy > 0.5)]

        return {
            "tempo": tempo,
            "key": key,
            "energy": round(energy, 3),
            "valence": round(valence, 3),
            "danceability": round(danceability, 3),
            "loudness": loudness,
            "duration_seconds": duration,
            "mood_label": mood_label,
        }

    @staticmethod
    def _demo_features(filename: str) -> dict:
        """Заглушка для тестирования без librosa."""
        return {
            "tempo": 120.0,
            "key": "C",
            "energy": 0.75,
            "valence": 0.6,
            "danceability": 0.8,
            "loudness": -8.0,
            "duration_seconds": 210.0,
            "mood_label": "energetic",
        }
