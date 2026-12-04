# AI-Powered Customer Support & FAQ Chatbot

An intelligent, contextual customer support and FAQ chatbot built with **Python (NLTK & Hugging Face Transformers)**, **FastAPI**, and **SQLite**. Designed to answer customer support inquiries accurately, maintain multi-turn conversational context, persist interaction logs for analytics, and escalate unresolved issues into support tickets.

---

## Key Features

- **Hybrid NLP Intent & Semantic Matching**
  - **NLTK Pipeline**: Contraction expansion, `punkt` tokenization, negation-aware stopword filtering, and `WordNet` lemmatization paired with TF-IDF n-gram cosine similarity (`scikit-learn`).
  - **Transformers Semantic Embeddings**: Uses Hugging Face `transformers` (`sentence-transformers/all-MiniLM-L6-v2` via `AutoTokenizer` + `AutoModel` mean pooling) for semantic understanding beyond exact keyword matches, with automatic fallback to NLTK TF-IDF in offline environments.
- **Contextual Multi-Turn Memory**
  - Tracks active topic/intent and extracted entities (`order_id` such as `#ORD-1042`, `email`, sentiment) per `session_id` in SQLite.
  - Resolves short follow-up queries (e.g., *"How long does shipping take?"* → *"What about international?"*, or *"Where is my order?"* → *"#ORD-1042"*) and affirmative/negative replies.
- **SQLite Interaction Logging & Analytics**
  - Logs every conversation turn (`user_message`, preprocessed tokens, `detected_intent`, `confidence`, `nlp_engine`, `context_applied`, `response_time_ms`, and user `feedback`).
  - Built-in **Logs & Analytics** tab in the web UI plus one-click CSV/JSON export.
- **Human Escalation & Support Tickets**
  - Detects frustration or repeated low-confidence queries and lets users create persistent support tickets in SQLite.
- **Modern Web UI & REST API**
  - Responsive single-page support dashboard served by FastAPI alongside interactive OpenAPI documentation at `/docs`.

---

## Architecture

```mermaid
flowchart LR
    UI["Web Chat UI / REST Client"] --> API["FastAPI Backend (/api/chat)"]
    API --> PREP["NLTK Preprocessor\n(Tokenize, Lemmatize, Entities)"]
    API --> CTX["SQLite Session Context\n(active_intent, order_id)"]
    PREP --> HYBRID["Hybrid Scoring Engine\n(Transformers + NLTK TF-IDF)"]
    CTX --> HYBRID
    FAQ[("data/faqs.json\n22 Intents")] --> HYBRID
    HYBRID --> API
    API --> DB[("SQLite Database\nsessions, logs, tickets")]
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Backend & API** | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| **NLP & ML** | NLTK (`punkt`, `stopwords`, `wordnet`), Hugging Face `transformers`, PyTorch, `scikit-learn` |
| **Database** | SQLite (`sqlite3`) |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript |
| **Testing** | Pytest, FastAPI `TestClient` |

---

## Project Structure

```text
ai-customer-support-chatbot/
├── app/
│   ├── __init__.py
│   ├── config.py                # Environment configuration & thresholds
│   ├── main.py                  # FastAPI app, routes & lifespan setup
│   ├── schemas.py               # Pydantic request/response models
│   ├── db/
│   │   ├── __init__.py
│   │   └── database.py          # SQLite schema, logging, analytics & tickets
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── preprocessor.py      # NLTK tokenization, lemmatization & entity extraction
│   │   ├── transformer_engine.py# Hugging Face Transformers embedding scorer
│   │   └── chatbot_engine.py    # Hybrid NLP + multi-turn contextual memory
│   └── static/
│       ├── index.html           # Support Chat, Logs/Analytics & FAQ Explorer UI
│       ├── styles.css           # Responsive dark UI theme
│       └── app.js               # Frontend state, API calls & feedback handlers
├── data/
│   └── faqs.json                # Customer support FAQ intents & follow-up graph
├── tests/
│   ├── test_nlp_and_db.py       # Unit tests for NLP, context & SQLite
│   └── test_api.py              # FastAPI endpoint integration tests
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/ai-customer-support-chatbot.git
cd ai-customer-support-chatbot
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the chatbot server
```bash
uvicorn app.main:app --reload
```

Open your browser at:
- **Chat UI & Analytics Dashboard**: `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger)**: `http://127.0.0.1:8000/docs`

> **Note:** On the first run with internet access, the app automatically downloads the required NLTK corpora (`punkt`, `stopwords`, `wordnet`) and caches the Hugging Face model (`sentence-transformers/all-MiniLM-L6-v2`). To force lightweight offline mode without downloading the transformer weights, set `USE_TRANSFORMERS=false`.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, active NLP engine, and FAQ count |
| `POST` | `/api/chat` | Send user message, get contextual reply, and log turn to SQLite |
| `GET` | `/api/sessions/{session_id}/history` | Retrieve chronological chat turns for a session |
| `POST` | `/api/sessions/{session_id}/reset` | Reset conversational memory for a session |
| `GET` | `/api/logs` | Paginated SQLite interaction logs (filterable by `intent` / `session_id`) |
| `GET` | `/api/logs/export?format=csv` | Download interaction logs as CSV or JSON |
| `POST` | `/api/feedback` | Submit helpful (`1`) or not helpful (`-1`) feedback on a `log_id` |
| `POST` | `/api/tickets` | Create a human escalation support ticket |
| `GET` | `/api/tickets` | List recent support tickets |
| `GET` | `/api/analytics` | Aggregated KPIs (confidence, latency, satisfaction, top intents) |
| `GET` | `/api/faqs` | Browse or search the FAQ knowledge base |

---

## Running Tests

```bash
pytest -v
```

---

## License

This project is licensed under the [MIT License](LICENSE).
