# Mini-Aaru — DSN x BCT LLM Agent Challenge

> Behavioural user simulation and personalised recommendation — built Nigerian.

## Architecture

```
Data (Yelp + Amazon + Goodreads)
        ↓
  Ingestion + Preprocessing  [Person A]
        ↓
  Persona Engine (LangChain + Claude)  [Person A]
        ↓
  ┌─────────────────┬──────────────────────┐
  │  Task A          │  Task B              │
  │  Review Simulator│  Recommendation Agent│
  │  [Person A]      │  [Person B]          │
  └─────────────────┴──────────────────────┘
        ↓
  Nigerian Context Layer (both agents)
        ↓
  FastAPI → Docker
```

## Quick Start

### 1. Clone & Setup

```bash
git clone <repo-url>
cd mini-aaru
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 2. Add Your Datasets

Place raw files in `data/raw/`:

| Dataset | Expected filename |
|---------|------------------|
| Yelp | `yelp_academic_dataset_review.json` |
| Amazon | `amazon_reviews.jsonl` (any category) |
| Goodreads | `goodreads_reviews.jsonl` |

### 3. Run the Pipeline (Person A)

```bash
# Dev mode (fast, small sample)
python run_pipeline.py --sample

# Full pipeline
python run_pipeline.py

# Test simulator only (no data needed)
python run_pipeline.py --test-only
```

### 4. Run the API

```bash
uvicorn api.main:app --reload --port 8000
# Visit: http://localhost:8000/docs
```

### 5. Docker

```bash
docker compose up --build
```

---

## API Endpoints

### `POST /simulate-review` — Task A

```json
{
  "persona": {
    "user_id": "yelp_abc123",
    "avg_rating": 4.1,
    "rating_style": "generous",
    "vocab_style": "pidgin-aware",
    "top_categories": ["food", "restaurants"],
    "source_domains": ["yelp"],
    "nigerian_context": true,
    "cold_start": false
  },
  "item_id": "item_001",
  "item_name": "Mama Cass Restaurant",
  "item_description": "Popular Lagos restaurant, known for pepper soup and owambe vibes.",
  "item_category": "food"
}
```

**Response:**
```json
{
  "user_id": "yelp_abc123",
  "item_id": "item_001",
  "predicted_rating": 4.5,
  "review_text": "Omo, this place e no dey joke! The pepper soup sweet me die...",
  "confidence": 0.82
}
```

### `POST /build-persona`

```json
{ "user_id": "yelp_abc123" }
```

### `POST /recommend` — Task B (Person B)

See Person B's implementation.

---

## Project Structure

```
mini-aaru/
├── src/
│   ├── schemas.py              # Shared contract (A ↔ B interface)
│   ├── ingestion/
│   │   ├── loaders.py          # Yelp + Amazon + Goodreads loaders
│   │   └── preprocess.py       # Clean, deduplicate, user stats
│   ├── persona/
│   │   ├── builder.py          # LangChain + Claude persona builder
│   │   └── nigerian_context.py # Nigerian context layer
│   └── agents/
│       └── review_simulator.py # Task A agent
├── api/
│   └── main.py                 # FastAPI app
├── data/
│   ├── raw/                    # Your dataset files go here
│   └── processed/              # Generated: unified.parquet, user_stats.parquet
├── run_pipeline.py             # Master build script
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Shared Contract (Person A → Person B)

The `UserPersona` schema in `src/schemas.py` is the interface between both teammates.

| Field | Type | Description |
|-------|------|-------------|
| `user_id` | string | Prefixed with source (`yelp_`, `amazon_`, `goodreads_`) |
| `avg_rating` | float 1–5 | Historical average |
| `rating_style` | enum | generous / critical / neutral |
| `vocab_style` | enum | formal / casual / pidgin-aware |
| `top_categories` | list[str] | User's top interest categories |
| `source_domains` | list[str] | Which platforms they reviewed on |
| `nigerian_context` | bool | Apply Nigerian localisation layer |
| `cold_start` | bool | True if < 5 reviews |

**Do not rename fields without telling your partner.**

## Evaluation Targets

| Metric | Target |
|--------|--------|
| RMSE (rating) | < 0.8 |
| BERTScore F1 | > 0.85 |
| ROUGE-L | > 0.3 |
| NDCG@10 | > 0.7 |

## Team

- **Person A** — Data, preprocessing, persona engine, Task A
- **Person B** — ChromaDB, recommendation agent, Task B, FastAPI wiring, Docker
