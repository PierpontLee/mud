# MUD: Multiclass Underground Decision-maker

A full-stack AI application for SWE402 Data Mining. A farmer enters soil and climate
readings in a web interface, and MUD recommends which of 22 crops to grow. An AI agent
(Google Gemini) combines three things:

1. **A trained data mining model** (RBF-SVM on 22 crops) served through FastAPI
2. **A RAG pipeline** over agricultural guides (TNAU, FAO, ICAR, NHB), with page-level citations
3. **An action tool** that saves the farm plan to MongoDB

## Architecture

| Container | Technology | Port |
|---|---|---|
| `frontend` | Streamlit | 8501 |
| `backend` | FastAPI: model service, RAG search, Gemini agent | 8000 |
| `mongo` | MongoDB 7: saved farm plans | internal only |

Agent tools: `predict_crop`, `compare_soil_profile`, `search_guides`, `save_farm_plan`.

## Run it (Docker)

Requirements: Docker Desktop (running) and a free Google Gemini API key
from https://aistudio.google.com. Ports 8000 and 8501 must be free.

1. Copy the example environment file and add your key:

   ```
   # Windows (PowerShell / cmd)
   copy .env.example .env
   # macOS / Linux
   cp .env.example .env
   ```

   Then open `.env` and replace `your_key_here` with your real Gemini API key.
   Keep `GEN_MODEL` as given, or set another available Gemini model.

2. Start everything with one command. This pulls the images from Docker Hub:

   ```
   docker compose up
   ```

3. Open the app at **http://localhost:8501**. The API documentation is at
   **http://localhost:8000/docs**.

4. In the sidebar click **Get recommendation**, then type `please save the plan`.

5. See the saved plan in the database:

   ```
   docker compose exec mongo mongosh --quiet --eval "db.getSiblingDB('mud').farm_plans.find().pretty()"
   ```

Stop with `Ctrl+C`, then `docker compose down` (add `-v` to also delete saved plans).

Docker Hub images:
- https://hub.docker.com/r/pierpontll/mud-backend
- https://hub.docker.com/r/pierpontll/mud-frontend

### Build the images from source instead

```
docker compose -f docker-compose.yml -f docker-compose.build.yml up --build
```

## Notes

- The Gemini free tier has rate limits. If a reply says the request failed (HTTP 429),
  wait a minute and try again.
- Page numbers in citations are PDF page numbers, which can differ from the printed page numbers.
- The model and the knowledge base are decision support only, not agronomic advice.
- No API keys are stored in this repository. The key is read from `.env` at run time.

## Repository layout

```
backend/app/       FastAPI app: main.py, model_service.py, rag.py, agent.py, storage.py
frontend/app.py    Streamlit interface
models/            trained model (crop_svm.joblib) and per-crop profiles
data/index/        RAG index (embeddings.npy, chunks.jsonl)
data/SOURCES.md    the source documents (not redistributed here)
notebooks/         01 EDA, 02 simulated corruption, 03 modelling, 04 RAG pipeline
docker-compose.yml          pulls images from Docker Hub
docker-compose.build.yml    adds local build instructions
```

## Data and sources

- Crop dataset: Crop Recommendation Dataset, 2,200 rows, 22 crops, 7 features
  (Mendeley Data, https://data.mendeley.com/datasets/2mht7hz98y).
- Knowledge base: see `data/SOURCES.md` for the full list of guides and their links.

## Local development (optional)

Uses [uv](https://docs.astral.sh/uv/):

```
uv sync
uv run uvicorn backend.app.main:app --reload
uv run streamlit run frontend/app.py
```

This needs a MongoDB at `localhost:27017`, or saved plans fall back to a local file.