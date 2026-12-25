import argparse
import time
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup

WIKI_API = "https://{lang}.wikipedia.org/w/api.php"
# Wikimedia asks API clients for a descriptive User-Agent with a contact URL
UA = "xfact-factchecker/1.0 (https://github.com/marcosciorio/xfact)"

FEED_MAX_RETRIES = 3
BACKOFF_BASE = 0.7
DEFAULT_TIMEOUT = 20


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": UA,
        "Accept-Language": "it,en;q=0.8",
    })
    return s


def api_get(session: requests.Session, url: str, params: dict) -> dict:
    last_err = None
    for attempt in range(FEED_MAX_RETRIES):
        try:
            r = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
            if r.status_code == 429:  # rate limited: wait as long as Wikipedia asks
                time.sleep(min(float(r.headers.get("Retry-After", 2)), 10))
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(BACKOFF_BASE * (2 ** attempt))
    raise RuntimeError(f"Wikipedia API error after {FEED_MAX_RETRIES} attempts: {last_err}")


def search_wikipedia(query: str, lang: str = "it", limit: int = 5) -> List[Dict]:
    """
    Cerca articoli su Wikipedia via API (list=search).
    Ritorna lista con dict {"title", "pageid"}.
    """
    url = WIKI_API.format(lang=lang)
    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,#che poi diventeranno 5 pro e 5 contro 
        "utf8": 1,
        "redirects": 1,
    }
    session = make_session()
    data = api_get(session, url, params)
    res = data.get("query", {}).get("search", []) or []
    out = []
    for r in res:
        title = r.get("title")
        pageid = r.get("pageid")
        if title and pageid:
            out.append({"title": title, "pageid": pageid})
    return out


def fetch_text_textextracts(pageid: int, title: str, lang: str, session: requests.Session) -> (str, str):
    """
    Prova a ottenere `extract` tramite prop=extracts.
    Ritorna (url, extract_text) — l'extract può essere vuoto.
    """
    url_api = WIKI_API.format(lang=lang)
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "pageids": str(pageid),
        "explaintext": 1,
        "exsectionformat": "plain",
        "inprop": "url",
        "redirects": 1,
        "utf8": 1,
    }
    j = api_get(session, url_api, params)
    pages = j.get("query", {}).get("pages", {}) or {}
    p = pages.get(str(pageid)) or next(iter(pages.values()), {})
    fullurl = p.get("fullurl") or f"https://{lang}.wikipedia.org/wiki/" + title.replace(" ", "_")
    extract = p.get("extract") or ""
    return fullurl, extract.strip()


def fetch_text_parse(title: str, lang: str, session: requests.Session) -> str:
    """
    Fallback: usa action=parse per ottenere HTML completo e da quello estrarre testo puro.
    """
    url_api = WIKI_API.format(lang=lang)
    params = {
        "action": "parse",
        "format": "json",
        "page": title,
        "redirects": 1,
        "prop": "text",
        "utf8": 1,
    }
    j = api_get(session, url_api, params)
    parse = j.get("parse", {})
    html_content = parse.get("text", {}).get("*", "")
    if not html_content:
        return ""
    soup = BeautifulSoup(html_content, "html.parser")
    # Rimuovi parti non utili: infobox, tabelle, note, link modifica
    for selector in ["table.infobox", "table.metadata", "sup.reference", ".mw-editsection", "div.thumb", "div.navbox"]:
        for el in soup.select(selector):
            el.decompose()
    # Estrai tutti i paragrafi
    paras = [p.get_text(" ", strip=True) for p in soup.select("p")]
    # Unisci con separatori
    text = "\n\n".join([p for p in paras if p])
    return text.strip()


def fetch_wikipedia_article(title: str, pageid: int, lang: str, session: requests.Session) -> Dict[str, str]:
    """
    Ottiene title, url, source, text usando textextracts + fallback parse se necessario
    """
    source = f"Wikipedia ({lang})"
    fullurl, extract_text = fetch_text_textextracts(pageid, title, lang, session)
    if not extract_text:  # fallback
        extract_text = fetch_text_parse(title, lang, session)
    return {
        "title": title,
        "url": fullurl,
        "source": source,
        "text": extract_text or ""
    }


def fetch_wikipedia_articles(query: str, lang: str = "it", limit: int = 10) -> List[Dict[str, str]]:
    session = make_session()
    hits = search_wikipedia(query, lang=lang, limit=limit)
    articles = []
    for h in hits:
        art = fetch_wikipedia_article(h["title"], h["pageid"], lang, session)
        articles.append(art)
        # piccola pausa per non sovraccaricare
        time.sleep(0.2)
    return articles
