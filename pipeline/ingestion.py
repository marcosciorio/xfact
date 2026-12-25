import mongo as mongo
from typing import List, Dict, Optional
import re

def post_articles_chunks(articles) -> List[dict]:  # CHIAMATA DAL CONTROLLER
    saved_articles = mongo.add_articles(articles)   # questi hanno _id
    total_chunks = 0
    for art in saved_articles:
        chunks = create_chunk(art)
        if chunks:
            mongo.add_chunks(chunks)
            total_chunks += len(chunks)
    print(f"[ingestion] Inseriti {len(saved_articles)} articoli e {total_chunks} chunks.")
    return saved_articles  # <-- RITORNA I DOC CON _id

def post_chunk_pdf (article, max_chars: int = 1200, overlap_sentences: int = 1) -> List[dict]: 
    """Usata dal pdf_controller per salvare chunks di un PDF."""
    chunk=create_chunk(article, max_chars=max_chars, overlap_sentences=overlap_sentences)
    print(f"[ingestion] Creati {len(chunk)} chunk dal PDF.")
    saved = mongo.add_chunks(chunk)
    print(f"[ingestion] Inseriti {len(saved)} chunks da PDF.")
    return saved

##FUNZIONI UTILI PER I CHUNKS
def create_chunk(article: dict, max_chars: int = 1200, overlap_sentences: int = 1) -> List[Dict]:
    """
    Riceve un articolo (dict con _id, title, url, text...) e crea i chunk.
    Tutto in un'unica funzione: split frasi -> raggruppamento -> costruzione documenti.
    """
    
    text = article.get("text")
    if not text:
        return []

    # --- Split in frasi che terminano con '.'
    parts = re.split(r'(?<=\.)\s+', text.strip())
    sentences = [s.strip() for s in parts if s.strip()]
    sentences = [s if s.endswith('.') else (s + '.') for s in sentences]

    # --- Raggruppa in chunk con limite max_chars e overlap
    chunks, buf, cur_len = [], [], 0
    for s in sentences:
        s_add = ((' ' if buf else '') + s)
        if cur_len + len(s_add) <= max_chars:
            buf.append(s)
            cur_len += len(s_add)
        else:
            if buf:
                chunks.append(' '.join(buf))
            # overlap
            if overlap_sentences > 0 and len(buf) >= overlap_sentences:
                buf = buf[-overlap_sentences:].copy()
                cur_len = len(' '.join(buf))
            else:
                buf, cur_len = [], 0
            # aggiungi la frase corrente
            if len(s) > max_chars:
                chunks.append(s)
                buf, cur_len = [], 0
            else:
                buf = [s]
                cur_len = len(s)
    if buf:
        chunks.append(' '.join(buf))

    # --- Costruisci documenti per Mongo
    chunk_docs = []
    article_id = article.get("_id")  # prendi l'ObjectId restituito da add_articles
    for i, ch in enumerate(chunks):
        chunk_docs.append({
            "article_id": article_id,    
            "order": i,
            "text": ch,
            "embedding": None,
            "source_url": article.get("url"),
            "source_title": article.get("title"),
            "published_at": article.get("published_at"),
        })
    #print(f"[ingestion] Articolo '{article.get('title')}' diviso in {len(chunk_docs)} chunks.")
    return chunk_docs



