"""Small wrapper around the Google Gen AI SDK, using the caller's own key."""
from __future__ import annotations

import os

from google import genai
from google.genai import types

import keys

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


def generate(prompt: str, *, temperature: float | None = None) -> str:
    client = genai.Client(api_key=keys.gemini_key())
    config = types.GenerateContentConfig(temperature=temperature) if temperature is not None else None
    resp = client.models.generate_content(model=MODEL, contents=prompt, config=config)
    return resp.text or ""
