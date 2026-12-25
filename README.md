# X-FACT 🔎 · AI fact checker with RAG and Gemini

X-FACT checks a claim against real sources. It asks **Gemini** for search queries that could confirm *and* refute the claim, collects articles from **NewsAPI** and **Wikipedia** (or from PDFs you upload), stores them in **MongoDB**, finds the passages closest to the claim with **sentence embeddings**, and asks Gemini for a verdict based only on those passages: **VERO** (true), **FALSO** (false) or **INSUFFICIENTE** (not enough evidence), with a confidence score, an explanation and the quoted passages linked to their source.

University project, Computer Engineering, University of Naples Federico II (2025). The interface is in Italian.

![Verdict](docs/screenshots/02-verdict.jpg)

## Bring your own API key

Nothing is paid by the app: every user pastes their **own Gemini API key** in the sidebar (free on [Google AI Studio](https://aistudio.google.com/apikey)). A NewsAPI key is optional ([free here](https://newsapi.org/register)); without it the web sources are Wikipedia only. The keys travel with each request as HTTP headers (`X-Gemini-Key`, `X-NewsAPI-Key`) and are never stored. When running locally you can also put them in a `.env` file.

## How it works

```
claim ──► Gemini: PRO and CONTRA search queries
            │
            ▼
      NewsAPI + Wikipedia  (or uploaded PDFs)
            │  articles → cleaned text → chunks
            ▼
         MongoDB  (articles, chunks)
            │  all-MiniLM-L6-v2 embeddings, cosine similarity
            ▼
   top-k passages, one per source
            │
            ▼
Gemini, answering only from those passages ──► verdict · confidence · explanation · quoted evidence
```

| | |
|---|---|
| ![Home](docs/screenshots/01-home.jpg) | ![Evidence](docs/screenshots/03-evidence.jpg) |
| **Claim input, keys and sources in the sidebar** | **Explanation and quoted passages with their source** |

## Tech stack

| Part | Technologies |
|---|---|
| Interface | Streamlit |
| API | FastAPI (`/verify`, `/verify_pdf`, `/sources`, `/reset`) |
| LLM | Google Gemini via the `google-genai` SDK |
| Retrieval | sentence-transformers `all-MiniLM-L6-v2`, cosine similarity |
| Sources | NewsAPI, Wikipedia API, PDF upload (PyPDF2), trafilatura for article text |
| Storage | MongoDB (pymongo); in-memory option with mongomock |

## Project structure

```
streamlit_app.py        UI: keys, sources, claim, results
main.py                 FastAPI app
controller.py           source adapters (NewsAPI, Wikipedia) and the claim pipeline
pdf_controller.py       the same pipeline on uploaded PDFs
rag.py                  embeddings, similarity search, verdict prompt
gemini.py, keys.py      Gemini client and the per-request user keys
mongo.py                MongoDB access
pipeline/               query generation, ingestion/chunking, source fetchers
```

## Run it locally

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # optional: your keys and MongoDB URI
```

Two processes, as in the original design:

```bash
uvicorn main:app --reload         # API on http://127.0.0.1:8000
streamlit run streamlit_app.py    # UI on http://localhost:8501
```

Or a single process, with no MongoDB needed:

```bash
FACTCHECK_API_URL=inprocess MONGODB_URI=memory streamlit run streamlit_app.py
```

## Deploy it (Streamlit Community Cloud)

The single-process mode is what a free hosted demo needs: create an app on [share.streamlit.io](https://share.streamlit.io) from this repository with `streamlit_app.py` as the entry point and these secrets:

```toml
FACTCHECK_API_URL = "inprocess"
MONGODB_URI = "memory"
```

Do not add your own keys there: each visitor uses theirs.

## Author

**Marco Sciorio** · [LinkedIn](https://www.linkedin.com/in/marco-sciorio-107a3a328) · [GitHub](https://github.com/marcosciorio)
