from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Iterable

from dotenv import load_dotenv

# Create da me
from pipeline.query_gen import generate_queries  
from pipeline.ingestion import post_articles_chunks
from rag import explain_claim_with_topk

# Fonti 
from pipeline.sources.newsapi_fetch import fetch_articles_from_queries_newsapi 
from pipeline.sources.wikipedia_fetch import fetch_wikipedia_articles


# ============================== Modelli =====================================

@dataclass
class Article:
    title: str
    url: str
    source: str
    text: Optional[str] = None


class BaseSource:
    """Interfaccia astratta per le fonti."""
    name: str = "base"

    def search(self, queries: List[str]) -> List[Article]:  # pragma: no cover
        raise NotImplementedError


# ============================ Adapter NewsAPI ================================

class NewsAPISource(BaseSource):
    """Adapter per NewsAPI che restituisce Article con (title, url, source, text)."""

    name = "newsapi"

    def __init__(
        self,
        *,
        language: str = "it",
        page_size: int = 10,
        with_content: bool = True,
        min_text_len: int = 400,
    ) -> None:
        self.language = language
        self.page_size = page_size
        self.with_content = with_content
        self.min_text_len = min_text_len
        self._fetch_fn = fetch_articles_from_queries_newsapi

    def search(self, queries: List[str]) -> List[Article]:
        raw = self._fetch_fn(
            queries,
            language=self.language,
            page_size=self.page_size,
            with_content=self.with_content,
            min_text_len=self.min_text_len,
        )
        out: List[Article] = []
        for r in raw:
            title = r.get("title")
            url = r.get("url")
            source_received = r.get("source")
            if source_received:
                source = f"NewsAPI:{source_received}"
            else:
                source = f"NewsAPI:{self.name}"
            text = r.get("text")
            if not (title and url and source):
                continue
            out.append(Article(title=title, url=url, source=source, text=text))
        return out


# =========================== Adapter Wikipedia ==============================

class WikipediaSource(BaseSource):
    name = "wikipedia"

    def __init__(self, *, language: str = "it", limit_per_query: int = 5):
        self.language = language
        self.limit_per_query = limit_per_query

    def search(self, queries: List[str]) -> List[Article]:
        out: List[Article] = []
        for q in queries:
            try:
                raw = fetch_wikipedia_articles(
                    q,
                    lang=self.language,
                    limit=self.limit_per_query
                )
            except Exception as e:
                print(f"[WikipediaSource][ERRORE] Query '{q}' fallita: {e}")
                continue

            for r in raw:
                title = r.get("title")
                url = r.get("url")
                text = r.get("text")
                if title:
                    source = f"Wikipedia ({self.language}):{title}"
                else:
                    source = f"Wikipedia ({self.language})"
                if not (title and url):
                    continue
                out.append(Article(title=title, url=url, source=source, text=text))
        return out


# =========================== Controller Fonti ================================

class SourcesController:
    """Registry + orchestrator per più fonti."""

    def __init__(self) -> None:
        self._registry: Dict[str, BaseSource] = {}
        self._active: List[str] = []

    def register(self, source: BaseSource) -> None:
        if source.name in self._registry:
            raise ValueError(f"Fonte già registrata: {source.name}")
        self._registry[source.name] = source

    def available_sources(self) -> List[str]:
        """Ritorna l'elenco delle fonti registrate (nomi)."""
        return sorted(self._registry.keys())

    def enable(self, names: Optional[Iterable[str]] = None) -> None:
        """Abilita un sottoinsieme di fonti; se None, abilita tutte."""
        if names is None:
            self._active = list(self._registry.keys())
        else:
            self._active = [n for n in names if n in self._registry]
        if not self._active:
            raise ValueError("Nessuna fonte attiva. Registra e abilita almeno una fonte.")

    @staticmethod
    def _dedup_by_url(items: List[Article]) -> List[Article]:
        seen = set()
        out: List[Article] = []
        for a in items:
            if a.url in seen:
                continue
            seen.add(a.url)
            out.append(a)
        return out

    def run_queries(self, queries: List[str]) -> List[Article]:
        """Esegue la ricerca su tutte le fonti attive con le query fornite."""
        bag: List[Article] = []
        per_source_counts: Dict[str, int] = {}
        for name in self._active:
            src = self._registry[name]
            try:
                res = src.search(queries)
                per_source_counts[name] = len(res)
                bag.extend(res)
            except Exception as e:
                print(f"[controller][ERRORE] La fonte '{name}' ha fallito: {e}")
                per_source_counts[name] = 0
                continue
        out = self._dedup_by_url(bag)
        print("[controller] Raccolta completata")
        for name, cnt in per_source_counts.items():
            print(f"  - {name}: {cnt} articoli")
        print(f"  Totale (dedup): {len(out)} articoli")
        return out

    def run_claim(self, claim: str, *, n_each: int = 1, top_k: int = 10) -> Dict[str, object]:
        qdict = generate_queries(claim, n_each=n_each)
        queries: List[str] = [*qdict.get("pro", []), *qdict.get("contro", [])]

        # 1) raccogli dagli adapter
        articles = self.run_queries(queries)

        # 2) persisti e ottieni i doc con _id
        try:
            persisted_docs = post_articles_chunks([asdict(a) for a in articles])
        except Exception as e:
            print(f"[controller][WARN] Persistenza articoli/chunk fallita: {e}")
            persisted_docs = []

        # 3) verdict + explain (+ confidence)
        verdict = "INSUFFICIENTE"
        explanation = ""
        confidence: float = 0.0
        highlights: List[Dict[str, str]] = []
        articles_id: List[str] = []

        try:
            explain = explain_claim_with_topk(claim, top_k=top_k, max_highlights=top_k)
            verdict = explain.get("verdict", "INSUFFICIENTE")
            explanation = explain.get("explanation", "")
            confidence = float(explain.get("confidence", 0.0)) 
            highlights = explain.get("highlights", []) or []
            articles_id = explain.get("articles_id", []) or []
        except Exception as e:
            print(f"[controller][WARN] Verifier Gemini non disponibile: {e}")

        # 4) filtra i persistiti in base agli IDs
        if articles_id:
            idset = set(articles_id)
            filtered_articles = [doc for doc in persisted_docs if str(doc.get("_id")) in idset]
        else:
            filtered_articles = persisted_docs

        print(f"[controller] Verdetto: {verdict} (confidenza: {confidence:.1f}%), articoli finali: {len(filtered_articles)}")

        return {
            "claim": claim,
            "queries": queries,
            "articles": filtered_articles,
            "verdict": verdict,
            "explanation": explanation,
            "confidence": confidence,        
            "highlights": highlights,
            "used_top_k": int(top_k),
        }
