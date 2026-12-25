from __future__ import annotations
import os
import json
import time
import argparse
from typing import List, Dict, Optional
import requests
from dotenv import load_dotenv
import trafilatura

import keys

NEWSAPI_ENDPOINT = "https://newsapi.org/v2/everything"

def _load_keys():
    # the caller's own key (X-NewsAPI-Key header) or NEWSAPI_KEY from .env
    return keys.newsapi_key()

def newsapi_everything(
    query: str,
    *,
    api_key: str,
    language: str = "it",
    page_size: int = 10,
    sort_by: str = "publishedAt",
    search_in: str = "title,description,content",
) -> Dict:
    params = {
        "q": query,
        "language": language,
        "pageSize": page_size,
        "sortBy": sort_by,
        "searchIn": search_in,
        "apiKey": api_key,
    }
    resp = requests.get(NEWSAPI_ENDPOINT, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "ok":
        raise RuntimeError(f"NewsAPI error: {data}")
    return data


def fetch_articles_from_queries_newsapi(
    queries: List[str],
    *,
    language: str = "it",
    page_size: int = 5, #che poi diventeranno 5 pro e 5 contro 
    with_content: bool = True,
    min_text_len: int = 400,
) -> List[Dict]:
    api_key = _load_keys()

    articles: List[Dict] = []
    seen_urls = set()

    for q in queries:
        data = newsapi_everything(
            q, api_key=api_key, language=language, page_size=page_size
        )
        items = data.get("articles", []) or []

        for it in items:
            url = it.get("url")
            title = it.get("title")
            if not url or not title:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)

            text: Optional[str] = None
            if with_content and trafilatura is not None:
                try:
                    downloaded = trafilatura.fetch_url(url, no_ssl=True) #no connessione sicura
                    #la trafilatura prende solo il testo dagli articoli
                    if downloaded:
                        text = trafilatura.extract(downloaded)
                except Exception:
                    text = None

            if with_content and (not text or len(text or "") < min_text_len):
                # Skippa se gli articoli sono troppo corti o vuoti
                continue

            source_name = (it.get("source") or {}).get("name") or "newsapi"

            articles.append(
                {
                    "title": title,
                    "url": url,
                    "source": source_name,
                    **({"text": text} if with_content else {}),
                }
            )

    print(f"[newsapi] Articoli trovati (deduplicati e filtrati): {len(articles)}")
    return articles
