from __future__ import annotations
from typing import Any, Dict, Iterable, List, Optional

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne
from pymongo.errors import BulkWriteError, ServerSelectionTimeoutError
from bson import ObjectId

# ---------------------------- Connection ------------------------------------

load_dotenv()

MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGODB_DB", "factchecker")

_client: Optional[MongoClient] = None
_db = None


def get_db():
    """Return a connected DB handle (initializes on first call)."""
    global _client, _db
    if _db is None:
        if MONGO_URI == "memory":
            # in-memory database (no MongoDB needed), used by the hosted demo
            import mongomock
            _client = mongomock.MongoClient()
        else:
            _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)
            # handshake early to fail-fast if creds/network are wrong
            _client.admin.command("ping")
        _db = _client[DB_NAME]
        ensure_indexes(_db)
    return _db


def ensure_indexes(db=None) -> None: 
    """creazioni di indici di ricerca e unicità"""
    #db = db or get_db()
    # Articles: URL unique (if present)
    db.articles.create_index("url", unique=True, sparse=True)
    #db.articles.create_index([("published_at", 1)])
    # Chunks: dedup key (article_id, order, run_id)
    db.chunks.create_index([("article_id", 1), ("order", 1)], unique=True, sparse=True)
    db.chunks.create_index([("article_id", 1)])



# ------------------------------ POST: Articles ------------------------------

def add_articles(articles: List[Dict[str, Any]]) : #-> List[Dict[str, Any]]
    """
    Insert-or-ignore (upsert-on-URL) list of articles.

    Each item should include at least: {title, url, source, text}
    If url is missing, falls back to (title, source) as a weak key.

    Returns the persisted documents (with _id) in the same order of the input
    for which a document exists (inserted or already present).
    """
    if not articles:
        return []
    db = get_db()

    ops: List[UpdateOne] = []
    for a in articles:
        key = {"url": a.get("url")} if a.get("url") else {"title": a.get("title"), "source": a.get("source")}
        if MONGO_URI == "memory":
            # mongomock does not support bulk_write with recent pymongo
            db.articles.update_one(key, {"$setOnInsert": a}, upsert=True)
            continue
        # Nuovo oggetto UpdateOne con upsert=True per evitare duplicati
        ops.append(UpdateOne(key, {"$setOnInsert": a}, upsert=True))

    if ops:
        try:
            db.articles.bulk_write(ops, ordered=False)
        except BulkWriteError as e:
            # Ignore duplicate key errors; other errors should propagate
            # You can inspect e.details if needed
            pass

    # Fetch back to include _id
    out: List[Dict[str, Any]] = []
    for a in articles:
        q = {"url": a.get("url")} if a.get("url") else {"title": a.get("title"), "source": a.get("source")}
        doc = db.articles.find_one(q)
        if doc:
            out.append(doc)
    return out


# ------------------------------ POST: Chunks --------------------------------

def add_chunks(chunks: List[Dict[str, Any]]) -> List[ObjectId]:
    """
    Bulk insert chunks.
    Usa un indice unico su (article_id, order, run_id) per evitare duplicati.
    Ritorna gli ObjectId inseriti (solo per i nuovi documenti).
    """
    if not chunks:
        return []
    db = get_db()

    # Normalizza article_id
    for c in chunks:
        aid = c.get("article_id")
        if not aid:
            raise ValueError("Ogni chunk deve avere un 'article_id'.")
        if isinstance(aid, str):
            c["article_id"] = ObjectId(aid)

    inserted_ids: List[ObjectId] = []
    try:
        res = db.chunks.insert_many(chunks, ordered=False)
        inserted_ids = list(res.inserted_ids)
    except BulkWriteError as e:
        # Alcuni duplicati potrebbero essere saltati
        details = e.details or {}
        write_errors = details.get("writeErrors", [])
        print(f"[mongo] add_chunks: {len(write_errors)} duplicati ignorati.")
    return inserted_ids



def delete_all() -> dict:
    """
    Cancella TUTTI i documenti da articles e chunks.
    Ritorna il conteggio eliminato per ciascuna collezione.
    """
    db = get_db()
    res_articles = db.articles.delete_many({})
    res_chunks = db.chunks.delete_many({})
    return {
        "articles_deleted": int(res_articles.deleted_count),
        "chunks_deleted": int(res_chunks.deleted_count),
    }