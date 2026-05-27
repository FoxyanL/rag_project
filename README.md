# RAG Project Assistant

Прототип веб-сервиса для студентов: AI-ассистент по управлению учебными и инженерными проектами на основе RAG.

## Что умеет

- Ищет ответы в локальной базе знаний.
- Работает с материалами по Agile, Scrum, Kanban, DevOps, ГОСТ и управлению проектами.
- Возвращает ответ с опорой на найденные источники.
Поддерживает опциональное подключение Hugging Face Inference API через переменную окружения `HUGGINGFACE_API_KEY` и `HUGGINGFACE_MODEL`.

## Запуск

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

После запуска откройте `http://127.0.0.1:8000`.

## Переменные окружения

- `HUGGINGFACE_API_KEY` - если задан, backend использует Hugging Face Inference API для генерации ответа по найденному контексту.
- `HUGGINGFACE_MODEL` - модель в Hugging Face Hub, по умолчанию `deepseek-ai/DeepSeek-V4-Pro`.
- `RAG_CHROMA_DIR` - путь к каталогу ChromaDB, по умолчанию `./chroma_db`.

## Структура

- `app/main.py` - FastAPI приложение и маршруты.
- `app/rag.py` - загрузка базы знаний, векторный поиск и генерация ответа.
- `app/knowledge_base/` - исходные документы базы знаний.
- `static/` - фронтенд.
