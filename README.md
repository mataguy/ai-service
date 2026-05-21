# AI Music Service

ИИ-модуль для анализа музыкальных произведений и генерации персонализированных плейлистов.
Интегрируется с self-hosted стриминговой платформой **Navidrome** через REST API.

---

## Быстрый старт

```bash
# 1. Положи MP3-файлы в папку ./music
mkdir music && cp ~/Music/*.mp3 music/

# 2. Создай .env
cp .env.example .env
# Отредактируй ANTHROPIC_API_KEY, NAVIDROME_USER, NAVIDROME_PASSWORD

# 3. Запусти весь стек одной командой
docker compose up -d

# 4. Navidrome откроется на http://localhost:4533
#    AI-сервис — http://localhost:8000
#    Swagger UI — http://localhost:8000/docs

# 5. Проиндексируй библиотеку
curl -X GET http://localhost:8000/library/sync
```

---

## API эндпоинты

| Метод | URL | Описание |
|-------|-----|----------|
| GET  | `/health` | Статус сервиса |
| POST | `/analyze` | Анализ аудиофайла (tempo, key, energy, valence…) |
| POST | `/playlist` | Плейлист по настроению + контексту |
| POST | `/mood` | Плейлист по свободному тексту («музыка для дождливого вечера») |
| GET  | `/library/sync` | Синхронизация библиотеки из Navidrome → ChromaDB |

### Примеры запросов

```bash
# Анализ трека
curl -X POST http://localhost:8000/analyze \
  -F "file=@song.mp3"

# Плейлист по настроению
curl -X POST http://localhost:8000/playlist \
  -H "Content-Type: application/json" \
  -d '{"mood": "energetic", "context": "workout", "limit": 15}'

# Свободный текстовый запрос
curl -X POST http://localhost:8000/mood \
  -H "Content-Type: application/json" \
  -d '{"text": "музыка для утренней пробежки под дождём", "limit": 10}'
```

---

## Архитектура

```
Пользователь
    │
    ▼
Frontend (React)          — плеер, кнопка «AI-подборка»
    │               │
    ▼               ▼
Navidrome       AI-сервис (FastAPI)
(стриминг)          │           │
    │           librosa      LLM (Claude)
    ▼               │           │
SQLite          ChromaDB ◄──────┘
                (векторный индекс)
```

**Поток данных:**
1. Пользователь нажимает «AI-подборка» → фронтенд отправляет `POST /mood` с текстом
2. AI-сервис отправляет текст в LLM → получает `{mood, context}` в JSON
3. AI-сервис запрашивает ChromaDB → получает ID треков по косинусному сходству
4. Фронтенд запрашивает стриминг треков у Navidrome по полученным ID

---

## Текст для диплома

> «ИИ-модуль реализован в виде независимого микросервиса на основе фреймворка
> FastAPI (Python 3.11) и интегрирован с музыкальной стриминговой платформой
> Navidrome через REST API, совместимый со стандартом OpenSubsonic.
> Акустический анализ треков выполняется библиотекой librosa: из аудиосигнала
> извлекаются темп, тональность, энергетика, валентность и танцевальность.
> Полученные числовые векторы признаков индексируются в векторной базе данных
> ChromaDB, что обеспечивает поиск треков по семантическому сходству за время
> O(log n). Интерпретация свободных текстовых запросов пользователя реализована
> через обращение к языковой модели Claude (Anthropic API), возвращающей
> структурированный JSON с параметрами настроения и контекста прослушивания.
> Взаимодействие между компонентами осуществляется через HTTP REST API;
> весь стек упакован в Docker Compose и разворачивается одной командой.»

---

## Структура проекта

```
ai-music-service/
├── ai_service/
│   ├── main.py              # FastAPI приложение, эндпоинты
│   ├── analyzer.py          # Акустический анализ (librosa)
│   ├── recommender.py       # Рекомендации (ChromaDB + LLM)
│   └── navidrome_client.py  # Клиент Navidrome (Subsonic API)
├── tests/
│   └── test_api.py          # Базовые тесты эндпоинтов
├── docker-compose.yml       # Navidrome + AI-сервис
├── Dockerfile               # Образ AI-сервиса
├── requirements.txt
└── README.md
```
