# fastapi-rag-service

Навчальний RAG-проєкт на FastAPI з шаровою архітектурою:

- web-шар: `web/routes.py`, `web/schemas.py`, `web/main.py`
- service-шар: `web/services/retrieval_service.py`
- backend-контракт + in-memory реалізація: `web/services/contracts.py`, `web/services/in_memory_backend.py`
- integration-шар (каркас): `web/integrations/qdrant_provider.py`, `web/integrations/llamaindex_provider.py`
- config-шар: `web/config.py`

## Швидкий старт

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Запуск API

```powershell
python -m uvicorn web.main:app --reload
```

## Запуск через Docker Compose

```powershell
docker compose up -d --build
```

API буде доступне на `http://localhost:8000`, Qdrant - на `http://localhost:6333`.

## Конфігурація backend

Проєкт читає змінні з `.env` (через `pydantic-settings`).

```powershell
Copy-Item .env.example .env
```

- `RETRIEVAL_BACKEND=in_memory` (за замовчуванням)
- `RETRIEVAL_BACKEND=qdrant` для збереження чанків у Qdrant
- `QDRANT_URL` або `QDRANT_HOST`/`QDRANT_PORT` для підключення
- `QDRANT_COLLECTION` (за замовчуванням `rag_chunks`)
- `VECTOR_SIZE` (за замовчуванням `64`)

Приклад для in-memory:

```powershell
$env:RETRIEVAL_BACKEND="in_memory"
python -m uvicorn web.main:app --reload
```

Приклад для Qdrant:

```powershell
$env:RETRIEVAL_BACKEND="qdrant"
$env:QDRANT_URL="http://localhost:6333"
python -m uvicorn web.main:app --reload
```

## Smoke-тест

```powershell
python -m pytest -q
```

## Поточний стан

- ✅ Перемикання retrieval backend: in-memory або Qdrant
- ✅ BGE embeddings (`BAAI/bge-small-en-v1.5`) для семантичного пошуку
- ✅ Локальний BGE reranker (`BAAI/bge-reranker-base`) для переранжування результатів
- ✅ EN-only валідація: документи і запити мають бути англійською
- Наступний інкремент: LLM-генерація відповідей, streaming, advanced filters

## EN-only режим

API автоматично відхиляє документи/запити, які містять більш ніж 10% non-ASCII символів.
Це гарантує коректну роботу з BGE моделями, тренованими на англійськіх даних.

## Google Gemini LLM

Для генерації відповідей використовується безкоштовна **Google Gemini** API.

1. Отримай API ключ на [Google AI Studio](https://aistudio.google.com/app/apikeys)
2. Встав у `.env`:
   ```
   GEMINI_API_KEY=твій-ключ-тут
   GEMINI_MODEL_NAME=gemini-1.5-flash
   ```
3. Використай endpoint `/api/generate`:
   ```powershell
   $body = @{
	 query = "What is Qdrant?"
	 context = @("Qdrant is a vector database", "It stores embeddings")
	 max_tokens = 512
   } | ConvertTo-Json
   Invoke-RestMethod "http://localhost:8000/api/generate" -Method Post -ContentType "application/json" -Body $body
   ```

