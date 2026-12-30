FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt \
 && python -c "import fastapi, uvicorn, pandas, numpy, sklearn, joblib, google.genai, dotenv, pymongo, pydantic; print('all imports OK')"

COPY backend/ backend/
COPY models/crop_svm.joblib models/crop_profiles.json models/
COPY data/index/embeddings.npy data/index/chunks.jsonl data/index/

ENV MODEL_DIR=/app/models INDEX_DIR=/app/data/index

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]