"""API keys for the current request.

Each user brings their own keys: the Streamlit UI sends them as the
X-Gemini-Key / X-NewsAPI-Key headers and the API stores them here for the
duration of the request. When a header is missing the value falls back to
the environment (.env), which is handy when running everything locally.
"""
from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

_gemini_key: ContextVar[Optional[str]] = ContextVar("gemini_key", default=None)
_newsapi_key: ContextVar[Optional[str]] = ContextVar("newsapi_key", default=None)


def set_request_keys(gemini: Optional[str], newsapi: Optional[str]) -> None:
    _gemini_key.set((gemini or "").strip() or None)
    _newsapi_key.set((newsapi or "").strip() or None)


def gemini_key() -> str:
    key = _gemini_key.get() or os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_GEMINI")
    if not key:
        raise RuntimeError(
            "Manca la chiave Gemini: inseriscila nella barra laterale "
            "(gratuita su https://aistudio.google.com/apikey)."
        )
    return key


def newsapi_key() -> str:
    key = _newsapi_key.get() or os.getenv("NEWSAPI_KEY")
    if not key:
        raise RuntimeError("Nessuna chiave NewsAPI: fonte NewsAPI saltata.")
    return key
