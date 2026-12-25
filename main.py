from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Header, Depends
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv

# importa il controller
from controller import SourcesController, NewsAPISource, WikipediaSource
from pdf_controller import analyze_pdf_claim
from mongo import delete_all
import keys
from google.genai import errors as genai_errors

load_dotenv()

# ------------------- FUNZIONE UNICA DI CONTROLLO FONTI ----------------------

def make_controller(
    active_sources: Optional[List[str]] = None,
    *,
    lang: str = "it",
    page_size: int = 10,
    wikipedia_limit: int = 5,
    no_content: bool = False,
) -> SourcesController:
    ctrl = SourcesController()
    ctrl.register(NewsAPISource(language=lang, page_size=page_size, with_content=not no_content, min_text_len=400))
    ctrl.register(WikipediaSource(language=lang, limit_per_query=wikipedia_limit))

    if not active_sources or any(s.lower() == "all" for s in active_sources):
        ctrl.enable()
        return ctrl

    available = set(ctrl.available_sources())
    requested = [s.lower() for s in active_sources]
    unknown = [s for s in requested if s not in available]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Fonti sconosciute: {unknown}. Disponibili: {sorted(available)}")

    ctrl.enable(requested)
    return ctrl

# ------------------- MODELLI DI I/O ---------------------------------

class ClaimRequest(BaseModel):
    claim: str
    n_each: int = 1                  # quante query PRO/CONTRO generare
    top_k: int = 8                   # quanti chunk/articoli simili restituire
    sources: Optional[List[str]] = Field(default=None)
    # (opzionali) override veloci dei parametri fonti
    lang: str = "it"
    page_size: int = 10
    wikipedia_limit: int = 5
    no_content: bool = False

class ArticleResponse(BaseModel):
    title: str
    url: str
    source: str
    text: Optional[str]

class Highlight(BaseModel):
    e_idx: int
    snippet: str
    stance: Optional[str] = None
    source_title: Optional[str] = None
    source_url: Optional[str] = None
    anchor_url: Optional[str] = None  
    article_id: Optional[str] = None  

class ClaimResponse(BaseModel):
    claim: str
    queries: List[str]
    articles: List[ArticleResponse]
    verdict: str
    explanation: Optional[str] = ""
    confidence: float = 0.0                 # <-- nuovo campo esposto nell'API
    highlights: List[Highlight] = []

# ------------------- CHIAVI API DELL'UTENTE --------------------------

async def use_request_keys(
    x_gemini_key: Optional[str] = Header(default=None),
    x_newsapi_key: Optional[str] = Header(default=None),
):
    """Ogni utente usa le proprie chiavi, inviate come header dalla UI."""
    keys.set_request_keys(x_gemini_key, x_newsapi_key)

# ------------------- APP FASTAPI -----------------------------------

app = FastAPI(
    title="Fact-Checking API",
    description="Servizio unificato per verificare claim usando fonti multiple",
    version="0.1.0",
    dependencies=[Depends(use_request_keys)],
)

# Inizializza il controller una sola volta
controller = SourcesController()
controller.register(NewsAPISource(language="it"))
controller.register(WikipediaSource(language="it"))
controller.enable()

# ------------------- ENDPOINTS -------------------------------------

@app.get("/")
async def root():
    return {"msg": "Fact-checking API pronta ✅"}

@app.get("/sources")
async def list_sources():
    """
    Restituisce l'elenco delle fonti disponibili (registrate nel controller).
    """
    tmp = make_controller(["all"])
    return {"available": tmp.available_sources()}

@app.post("/verify", response_model=ClaimResponse)
async def verify_claim(payload: ClaimRequest):
    """
    Prende una claim e ritorna articoli rilevanti dalle fonti attive.
    """
    controller = make_controller(
        active_sources=payload.sources,
        lang=payload.lang,
        page_size=payload.page_size,
        wikipedia_limit=payload.wikipedia_limit,
        no_content=payload.no_content,
    )

    try:
        result = controller.run_claim(payload.claim, n_each=payload.n_each, top_k=payload.top_k)
    except RuntimeError as e:  # e.g. missing Gemini key
        raise HTTPException(status_code=400, detail=str(e)) from e
    except genai_errors.ClientError as e:  # e.g. invalid key or quota exhausted
        raise HTTPException(status_code=400, detail=f"Gemini ha rifiutato la richiesta: {e.message or e}") from e
    
    return {
        "claim": payload.claim,
        "queries": result["queries"],
        "articles": result["articles"],
        "verdict": result["verdict"],
        "highlights": result.get("highlights", []) or [],
        "explanation": result.get("explanation", ""),
        "confidence": float(result.get("confidence", 0.0)),   # <-- propagazione confidenza
    }

@app.post("/reset")
async def reset_db():
    """
    Svuota completamente le collezioni 'articles' e 'chunks'.
    Ritorna i conteggi eliminati.
    """
    try:
        res = delete_all()
        return {"status": "ok", **res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset fallito: {e}") from e

@app.post("/verify_pdf")
async def verify_pdf(claim: str = Form(...), file: UploadFile = File(...)):
    """
    Analizza una claim confrontandola con un PDF caricato.
    (Se il tuo analyze_pdf_claim ora restituisce anche 'confidence',
    verrà già incluso nel payload di ritorno di quella funzione.)
    """
    try:
        content = await file.read()
        result = analyze_pdf_claim(content, claim, filename=file.filename)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore analisi PDF: {e}") from e
