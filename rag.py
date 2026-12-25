from __future__ import annotations
import os, json, re
from typing import List, Dict, Optional, Any

import gemini

import mongo
import urllib.parse  # per creare anchor nel url
import numpy as np
from sentence_transformers import SentenceTransformer
_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")



# ------------------------------ Prompting ------------------------------------

_SYSTEM_RULES = """
Sei un verificatore di fatti.
Riceverai UNA claim e un elenco di EVIDENZE (estratti) provenienti da fonti
memorizzate nel database.

REGOLE:
- Usa SOLO le evidenze fornite. Non introdurre conoscenza esterna.
- Valuta la claim in base al bilanciamento delle evidenze:
  • Se la maggioranza delle evidenze è coerente con la claim → VERDETTO = VERO.
  • Se la maggioranza delle evidenze contraddice la claim → VERDETTO = FALSO.
  • Se le evidenze sono troppo poche, troppo ambigue o in conflitto senza prevalenza → VERDETTO = INSUFFICIENTE.
- Essere flessibile: non richiedere prove assolute, ma valuta se gli estratti sono fortemente a favore o contro.
- Mantieni il verdetto in maiuscolo: "VERO", "FALSO", o "INSUFFICIENTE".
- Se richiesto di spiegare, fornisci una breve motivazione logica basata SOLO sugli estratti usati.
- Includi anche un campo numerico "confidence" (0–100) che esprime la sicurezza del verdetto in percentuale.

Formato JSON di output (esatto):
{
  "verdict": "VERO" | "FALSO" | "INSUFFICIENTE",
  "explanation": "<breve spiegazione, max 120 parole, basata SOLO sugli estratti>",
  "confidence": <numero intero o float tra 0 e 100>,
  "highlights": [
    {
      "e_idx": <int>,               
      "snippet": "<citazione testuale entro 300 caratteri>",
      "stance": "SUPPORTA" | "SMENTISCE" | "NEUTRO"
    }
  ]
}
"""

def _format_evidence(chunks: List[Dict[str, Any]], max_chars: int = 1200) -> str:
    lines = []
    for i, ch in enumerate(chunks, start=1):
        txt = (ch.get("text") or "").strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars].rstrip() + "…"
        title = ch.get("source_title") or ch.get("title") or ""
        url = ch.get("source_url") or ch.get("url") or ""
        lines.append(f"[E{i}] title: {title}\nurl: {url}\ntext: {txt}")
    return "\n\n".join(lines)


def _parse_json_block(raw: str) -> Optional[Dict[str, Any]]:
    s = raw.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(s[start:end+1])
        except Exception:
            return None
    return None


def _parse_verdict_only(raw: str) -> str:
    data = _parse_json_block(raw)
    if isinstance(data, dict):
        verdict = str(data.get("verdict", "")).upper().strip()
        if verdict in {"VERO", "FALSO", "INSUFFICIENTE"}:
            return verdict

    # fallback keyword
    s_up = raw.upper()
    if re.search(r"\bVERO|TRUE|CONFIRMED\b", s_up): return "VERO"
    if re.search(r"\bFALSO|FALSE|FAKE\b", s_up):    return "FALSO"
    return "INSUFFICIENTE"

def _normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _build_fragment(snippet: str, prefix: str = "", suffix: str = "") -> str:
    """
    Costruisce il fragment #:~:text=… con (eventuale) prefix/suffix per
    essere più robusti ai duplicati.
    """
    snip = _normalize_spaces(snippet)[:180]
    pre  = _normalize_spaces(prefix)[:60]
    suf  = _normalize_spaces(suffix)[:60]

    enc = lambda x: urllib.parse.quote(x, safe="-',()")

    if pre and suf:
        return f"#:~:text={enc(pre)}-,{enc(snip)},-{enc(suf)}"
    elif pre:
        return f"#:~:text={enc(pre)}-,{enc(snip)}"
    elif suf:
        return f"#:~:text={enc(snip)},-{enc(suf)}"
    else:
        return f"#:~:text={enc(snip)}"

def _build_scroll_to_text_url(url: str, snippet: str, chunk_text: str = "") -> str:
    """
    Ritorna un URL con fragment #:~:text=… per scorrere alla frase citata.
    Se lo snippet manca, usa un estratto dal chunk. Prova a derivare prefix/suffix.
    """
    base = (url or "").split("#")[0]
    if not base:
        return url or ""

    snip = _normalize_spaces(snippet)
    if not snip and chunk_text:
        snip = _normalize_spaces(chunk_text[:160])

    pre = suf = ""
    if snip and chunk_text:
        t = _normalize_spaces(chunk_text)
        i = t.find(snip)
        if i != -1:
            pre = t[max(0, i-40):i]
            suf = t[i+len(snip): i+len(snip)+40]

    fragment = _build_fragment(snip, pre, suf) if snip else ""
    return f"{base}{fragment}" if fragment else base


def _merge_highlights_metadata(
    highlights: List[Dict[str, Any]], chunks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    out = []
    for h in (highlights or []):
        try:
            e_idx = int(h.get("e_idx", 0))
        except Exception:
            continue
        if not (1 <= e_idx <= len(chunks)):
            continue

        ch = chunks[e_idx - 1]
        src_title = ch.get("source_title") or ch.get("title") or ""
        src_url   = ch.get("source_url") or ch.get("url") or ""
        chunk_txt = ch.get("text") or ""

        snippet = (h.get("snippet") or "").strip()
        if not snippet:
            snippet = (chunk_txt[:160]).strip()

        out.append({
            "e_idx": e_idx,
            "snippet": snippet,
            "stance": (h.get("stance") or "NEUTRO").upper(),
            "source_title": src_title,
            "source_url": src_url,
            "anchor_url": _build_scroll_to_text_url(src_url, snippet, chunk_txt),  # <<<
            "article_id": str(ch.get("article_id") or ""),
        })
    return out

# ------------------------------ Find top k similar chunks  --------------------------------
def find_topk_similar_chunks(claim: str, top_k: int = 30) -> list[dict]:  # CHIAMA DAL rag
    print("[rag] Cerco chunks simili per la claim...")
    embed_and_update_chunks()
    return search_similar_chunks(claim, top_k)

def find_topk_similar_chunks_pdf(claim: str, top_k: int = 30) -> list[dict]:  # CHIAMA DAL rag
    print("[rag][pdf] Cerco chunks simili per la claim...")
    embed_and_update_chunks()
    return search_similar_chunks_pdf(claim, top_k)

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Ritorna embedding per lista di testi."""
    if not texts:
        return []
    return _model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).tolist()

def embed_and_update_chunks(limit: int = 200):
    """Leggi chunks senza embedding, genera embeddings e aggiorna in Mongo."""
    db = mongo.get_db()
    cur = db.chunks.find({"embedding": None}, {"_id": 1, "text": 1}).limit(limit)
    chunks = list(cur)
    if not chunks:
        return 0
    ids = [c["_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    embs = embed_texts(texts)
    for _id, emb in zip(ids, embs):
        db.chunks.update_one({"_id": _id}, {"$set": {"embedding": emb}})
    print(f"[rag] Aggiornati {len(chunks)} chunks con embedding.")
    return len(chunks)

def search_similar_chunks(claim: str, top_k: int = 30) -> list[dict]:
    """Embed claim, confronta con chunks e ritorna top-k da articoli diversi."""
    db = mongo.get_db()
    claim_emb = np.array(embed_texts([claim])[0])

    # leggi tutti i chunks con embedding
    cur = db.chunks.find(
        {"embedding": {"$ne": None}},
        {"_id": 1, "article_id": 1, "text": 1, "embedding": 1,
         "source_title": 1, "source_url": 1}
    )
    results = []
    for ch in cur:
        emb = np.array(ch["embedding"], dtype=float)
        sim = float(np.dot(claim_emb, emb) / (np.linalg.norm(claim_emb) * np.linalg.norm(emb)))
        ch["similarity"] = sim
        results.append(ch)

    # ordina per similarità
    results = sorted(results, key=lambda x: x["similarity"], reverse=True)

    # prendi max 1 chunk per articolo (diverse fonti)
    seen_articles = set()
    diverse_results = []
    for r in results:
        aid = str(r.get("article_id"))
        if aid in seen_articles:
            continue
        diverse_results.append(r)
        seen_articles.add(aid)
        if len(diverse_results) >= top_k:
            break

    print(f"[rag] Trovati {len(diverse_results)} chunks unici da {len(seen_articles)} articoli diversi.")
    return diverse_results

## FUNZIONE UTILI PER APPLICE IL COSINE SIMILARITY
def search_similar_chunks_pdf(claim: str, top_k: int = 30) -> list[dict]:
    """Embed claim, confronta con chunks e ritorna top-k da articoli diversi."""
    db = mongo.get_db()
    claim_emb = np.array(embed_texts([claim])[0])

    # leggi tutti i chunks con embedding
    cur = db.chunks.find(
        {"embedding": {"$ne": None}},
        {"_id": 1, "article_id": 1, "text": 1, "embedding": 1,
         "source_title": 1, "source_url": 1}
    )
    results = []
    for ch in cur:
        emb = np.array(ch["embedding"], dtype=float)
        sim = float(np.dot(claim_emb, emb) / (np.linalg.norm(claim_emb) * np.linalg.norm(emb)))
        ch["similarity"] = sim
        results.append(ch)

    # ordina per similarità
    results = sorted(results, key=lambda x: x["similarity"], reverse=True)

    print(f"[rag][pdf] Trovati {len(results)} chunks simili.")
    return results

# ------------------------------ Public API -----------------------------------
## FUNZIONE PRINCIPALE

def explain_claim_with_topk(
    claim: str,
    *,
    top_k: int = 30,
    max_chars_per_chunk: int = 1200,
    max_highlights: int = 5,
) -> Dict[str, Any]:
    """
    Valuta una claim basandosi sui top-k chunk dal DB.

    Ritorna:
    {
      "verdict": "VERO|FALSO|INSUFFICIENTE",
      "explanation": "<string>",
      "confidence": <float 0-100>,
      "highlights": [
        {"e_idx": int, "snippet": str, "stance": "...", "source_title": str, "source_url": str}
      ],
      "articles_id": [ "<id1>", "<id2>", ... ]
    }
    """
    if not find_topk_similar_chunks:
            raise RuntimeError("find_topk_similar_chunks non disponibile.")

    chunks = find_topk_similar_chunks(claim, top_k=top_k)
    if not chunks:
        return {
            "verdict": "INSUFFICIENTE",
            "explanation": "",
            "confidence": 0.0,
            "highlights": [],
            "articles_id": []
        }

    # Prepara evidenze testuali per Gemini
    evidence = _format_evidence(chunks, max_chars=max_chars_per_chunk)
    prompt = f"""{_SYSTEM_RULES}

CLAIM:
{claim}

EVIDENZE:
{evidence}
"""
    raw = gemini.generate(prompt, temperature=0)

    # parsing risposta
    data = _parse_json_block(raw) or {}
    verdict = _parse_verdict_only(raw)
    explanation = (data.get("explanation") or "").strip()
    confidence = float(data.get("confidence", 0)) 
    highlights_raw = data.get("highlights") or []
    highlights_raw = highlights_raw[:max_highlights] if isinstance(highlights_raw, list) else []
    highlights = _merge_highlights_metadata(highlights_raw, chunks)

    # Estrai gli article_id unici dai chunks
    articles_id = []
    for ch in chunks:
        aid = str(ch.get("article_id") or "")
        if aid and aid not in articles_id:
            articles_id.append(aid)
    print(f"[rag] Verdetto: {verdict}, highlights: {len(highlights)}")
    print(f"[rag] Articoli unici usati: {len(articles_id)}")
    # for art in articles_id:
    #     print (f"  - Articolo usato: {art}")
    return {
        "verdict": verdict,
        "explanation": explanation,
        "confidence": confidence, 
        "highlights": highlights,
        "articles_id": articles_id
    }

def explain_claim_with_topk_pdf(
    claim: str,
    *,
    top_k: int = 30,
    max_chars_per_chunk: int = 1200,
    max_highlights: int = 5,
) -> Dict[str, Any]:
    print("[rag][PDF] Spiegazione claim con chunk da PDF")
    """
    Valuta una claim basandosi SOLO sui top-k chunk provenienti da PDF
    (es. 'source' == 'PDF Upload' o 'url' che inizia con 'file://').

    Ritorna:
    {
      "verdict": "VERO|FALSO|INSUFFICIENTE",
      "explanation": "<string>",
      "confidence": <float 0-100>,
      "highlights": [
        {"e_idx": int, "snippet": str, "stance": "...", "source_title": str, "source_url": str, "anchor_url": str, "article_id": str}
      ]
    }
    """
    if not find_topk_similar_chunks_pdf:
        raise RuntimeError("find_topk_similar_chunks_pdf non disponibile.")

    # 1) Recupera un pool di chunk simili (prendiamo un po' più di top_k per poi filtrare ai soli PDF)
    pool_size = max(top_k * 3, top_k)
    pool = find_topk_similar_chunks_pdf(claim, top_k=pool_size) or []

    # 2) Filtra SOLO i chunk che provengono da PDF
    def _is_pdf_chunk(ch: Dict[str, Any]) -> bool:
        src = (ch.get("source") or "").lower()
        url = (ch.get("source_url") or ch.get("url") or "").lower()
        # euristiche standard per i tuoi PDF
        return (
            "pdf" in src or
            src.strip() == "pdf upload" or
            url.startswith("file://")
        )

    pdf_chunks = [ch for ch in pool if _is_pdf_chunk(ch)]
    pdf_chunks = pdf_chunks[:top_k]
    print(f"[rag][PDF] Trovati {len(pdf_chunks)} chunk da PDF su {len(pool)} totali.")

    if not pdf_chunks:
        return {
            "verdict": "INSUFFICIENTE",
            "explanation": "",
            "confidence": 0.0,
            "highlights": [],
        }

    # 3) Prepara evidenze per Gemini
    evidence = _format_evidence(pdf_chunks, max_chars=max_chars_per_chunk)
    
    
    prompt = f"""{_SYSTEM_RULES}

CLAIM:
{claim}

EVIDENZE:
{evidence}
"""
    
    raw = gemini.generate(prompt, temperature=0)

    # 4) Parsing risposta
    data = _parse_json_block(raw) or {}
    verdict = _parse_verdict_only(raw)
    explanation = (data.get("explanation") or "").strip()
    confidence = float(data.get("confidence", 0)) 

    highlights_raw = data.get("highlights") or []
    highlights_raw = highlights_raw[:max_highlights] if isinstance(highlights_raw, list) else []

    # 5) Arricchisci highlights con metadati chunk (titolo/url/anchor ecc.)
    highlights = _merge_highlights_metadata(highlights_raw, pdf_chunks)

    print(f"[rag][PDF] Verdetto: {verdict}, highlights: {len(highlights)}")

    return {
        "verdict": verdict,
        "explanation": explanation,
        "confidence": confidence, 
        "highlights": highlights,
    }
