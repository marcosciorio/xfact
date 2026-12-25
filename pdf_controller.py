
import io
import os
from typing import List, Dict, Any
from bson import ObjectId

import PyPDF2

# Importa le tue utilità esistenti
from pipeline.ingestion import create_chunk, post_articles_chunks
from rag import explain_claim_with_topk_pdf

def _jsonify_bson(obj):
    """
    Converte ricorsivamente ObjectId (e altri tipi BSON non JSON-serializzabili) in stringhe.
    """
    if isinstance(obj, ObjectId):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonify_bson(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify_bson(x) for x in obj]
    return obj


def _extract_text_from_pdf(content: bytes) -> str:
    """
    Estrae il testo da un PDF (in bytes) usando PyPDF2.
    Ritorna tutto il testo concatenato.
    """
    reader = PyPDF2.PdfReader(io.BytesIO(content))
    chunks = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt:
            chunks.append(txt)
    return "\n".join(chunks).strip()


def analyze_pdf_claim(
    pdf_content: bytes,
    claim: str,
    filename: str = "documento.pdf",
    *,
    max_chars: int = 1200,
    overlap_sentences: int = 1,
    top_k: int = 30,
    max_highlights: int = 4,
) -> Dict[str, Any]:
    """
    Analizza un PDF rispetto a una claim:
    - Estrae il testo dal PDF
    - Costruisce un "article dict"
    - **Persistenza**: usa post_articles_chunks([article]) che crea e salva i chunk con article_id.
    - Richiama explain_claim_with_topk_pdf per ottenere verdetto/spiegazione/highlights/confidence.
    - Ritorna payload con info utili.
    """

    print(f"[pdf_controller] Analizzo PDF '{filename}' per la claim '{claim}'")

    # 1) Estrazione testo
    text = _extract_text_from_pdf(pdf_content)
    print(f"[pdf_controller] Estratto {len(text)} caratteri di testo dal PDF '{filename}'")

    # 2) Costruzione articolo base
    title = os.path.splitext(os.path.basename(filename or "documento.pdf"))[0]
    article = {
        "title": title,
        "url": f"file://{filename}",
        "source": "PDF Upload",
        "text": text,
    }

    # 3) Persistenza **atomica** (article + chunks con article_id) via post_articles_chunks
    try:
        persisted = post_articles_chunks([article]) or []
        if not persisted:
            raise RuntimeError("Persistenza PDF fallita: nessun documento restituito.")
        # l'articolo persistito con _id
        persisted_article = persisted[0]
    except Exception as e:
        # Se qui qualcosa fallisce, evita il 500 e spiega la causa
        raise RuntimeError(f"Persistenza articoli/chunk fallita: {e}")

    # 4) Verdetto con Gemini (userà i chunk già in DB)
    verdict_data = explain_claim_with_topk_pdf(
        claim,
        top_k=top_k,
        max_chars_per_chunk=max_chars,
        max_highlights=top_k,
    )

    verdict = verdict_data.get("verdict", "INSUFFICIENTE")
    explanation = verdict_data.get("explanation", "")
    confidence = float(verdict_data.get("confidence", 0.0))  # << aggiunta
    highlights = verdict_data.get("highlights", []) or []

    print(f"[pdf_controller] Verdetto: {verdict} (confidenza: {confidence:.1f}%), highlights: {len(highlights)}")

    payload = {
        "claim": claim,
        "article": persisted_article,            # articolo con _id
        "verdict": verdict,
        "explanation": explanation,
        "confidence": confidence,               
        "highlights": highlights,
        "used_top_k": int(top_k),
    }
    
    return _jsonify_bson(payload) 
