from __future__ import annotations
import os
import sys
import json
from typing import List, Dict

import gemini

DEFAULT_CLAIM = "Il cessate il fuoco a Gaza è stato firmato"


def _parse_json(text: str) -> Dict[str, List[str]]:
    start = text.find("{")
    end = text.rfind("}") + 1
    if start < 0 or end <= 0:
        raise ValueError("La risposta del modello non contiene JSON valido.")
    data = json.loads(text[start:end])
    if not isinstance(data, dict) or "pro" not in data or "contro" not in data:
        raise ValueError("JSON invalido: attese le chiavi 'pro' e 'contro'.")
    return data


def generate_queries(claim: str, n_each: int = 1) -> Dict[str, List[str]]:
    """Genera query PRO e CONTRO usando Gemini, senza alcun fallback."""
    prompt = f"""
Sei un generatore di query per fact-checking.
Claim: \"\"\"{claim}\"\"\"

Crea DUE liste di query concise e mirate in italiano:
- "pro": query per trovare fonti che confermano/supportano la claim.
- "contro": query per trovare fonti che smentiscono/confutano.

Regole:
- Massimo {n_each} query per lista.
- Preferisci parole-chiave (nomi, luoghi, date, organizzazioni).
- Se utile, usa operatori (site:, inurl:, filetype:pdf) con parsimonia.
- Niente spiegazioni: restituisci SOLO JSON valido nel formato:
{{
  "pro": ["q1","q2",...],
  "contro": ["q1","q2",...]
}}
"""
    data = _parse_json(gemini.generate(prompt).strip())

    data["pro"] = list(map(str, data.get("pro", [])))[:n_each]
    data["contro"] = list(map(str, data.get("contro", [])))[:n_each]
    print (f'[query_gen] Generato {len(data["pro"])} query PRO e {len(data["contro"])} CONTRO.')
    print (f'[query_gen] PRO: {data["pro"]}')
    print (f'[query_gen] CONTRO: {data["contro"]}')
    return data
