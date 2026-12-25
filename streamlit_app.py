# app.py
import os
import json
import requests
import streamlit as st

# ===================== CONFIG =====================
DEFAULT_API = "http://127.0.0.1:8000/verify"
# "inprocess": run the FastAPI app inside Streamlit (single process, used by the hosted demo)
INPROCESS = "inprocess"
API_URL = os.getenv("FACTCHECK_API_URL", DEFAULT_API)

st.set_page_config(page_title="🔎 Fact-Checker", layout="wide")

# ===================== STILE =====================
st.markdown("""
<style>
html, body, [class*="css"] { background: #f8f5eb; }
:root { --ink:#111; --muted:#666; --border:#cfc8b5; --paper:#fff; }

.headline{
  font-family: 'Georgia', serif;
  font-size: 44px; font-weight: 800; color: var(--ink);
  text-align:center; letter-spacing:.5px;
  border-bottom: 3px double var(--ink);
  margin: 8px 0 18px; padding-bottom: 8px;
}
.kicker{
  text-align:center; font-style:italic; color:#555; margin-bottom: 16px;
}

.article{
  background: var(--paper);
  border:1px solid var(--border);
  padding:18px 20px; margin-bottom:22px;
  box-shadow:2px 2px 6px rgba(0,0,0,.08);
}
.title a{ color:var(--ink) !important; text-decoration:none; }
.title a:hover{ text-decoration:underline; }
.source{ color:var(--muted); font-size:14px; margin:6px 0 12px; }
.text{ text-align:justify; line-height:1.55; font-size:16px; }

.badge{
  display:inline-block; padding:2px 8px; font-size:12px;
  border:1px solid #999; color:#333; background:#f0ede3; border-radius:3px;
  margin-right:6px; margin-bottom:6px;
}

section[data-testid="stSidebar"] .block-container{ padding-top: 24px; }
label{ font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ===================== HELPERS =====================
@st.cache_resource(show_spinner="Avvio del motore di fact-checking…")
def _local_client():
    from fastapi.testclient import TestClient
    import main
    return TestClient(main.app, raise_server_exceptions=False)

def _api_headers():
    """Le chiavi dell'utente viaggiano come header verso l'API, a ogni richiesta."""
    h = {}
    if st.session_state.get("gemini_key"):
        h["X-Gemini-Key"] = st.session_state["gemini_key"].strip()
    if st.session_state.get("newsapi_key"):
        h["X-NewsAPI-Key"] = st.session_state["newsapi_key"].strip()
    return h

def _raise_for_status(r):
    """Like raise_for_status, but shows the API's own error message."""
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = None
        raise RuntimeError(detail or f"HTTP {r.status_code}")

def _http(method: str, url: str, **kwargs):
    kwargs["headers"] = {**kwargs.get("headers", {}), **_api_headers()}
    if url.startswith(INPROCESS):
        path = url[len(INPROCESS):] or "/"
        kwargs.pop("timeout", None)  # not supported by TestClient
        return _local_client().request(method, path, **kwargs)
    return requests.request(method, url, **kwargs)

@st.cache_data(show_spinner=False)
def fetch_sources_list(api_verify_url: str):
    try:
        sources_url = (api_verify_url or DEFAULT_API).replace("/verify", "/sources")
        r = _http("GET", sources_url, timeout=10)
        r.raise_for_status()
        data = r.json()
        avail = data.get("available") or []
        return sorted([s.lower() for s in avail])
    except Exception:
        # fallback
        return ["newsapi", "wikipedia"]

def call_backend(api: str, payload: dict):
    r = _http("POST", api, json=payload, timeout=180)
    _raise_for_status(r)
    return r.json()

def call_backend_pdf(base_api: str, claim_text: str, file):
    """
    Chiama /verify_pdf con form-data: claim + file PDF.
    """
    base = (base_api or DEFAULT_API)
    if base.endswith("/verify"):
        base = base[:-7]
    url = base.rstrip("/") + "/verify_pdf"
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    data = {"claim": claim_text}
    r = _http("POST", url, data=data, files=files, timeout=300)
    _raise_for_status(r)
    return r.json()

# ===================== SIDEBAR =====================
with st.sidebar:
    st.markdown("### 🔑 Le tue chiavi API")
    st.text_input(
        "Gemini API key", key="gemini_key", type="password", placeholder="AIza…",
        help="Serve per generare le query e il verdetto. Viene inviata solo con le tue richieste e non viene salvata.",
    )
    st.caption("Gratuita su [Google AI Studio](https://aistudio.google.com/apikey).")
    st.text_input(
        "NewsAPI key (facoltativa)", key="newsapi_key", type="password",
        help="Senza questa chiave le fonti web sono solo Wikipedia.",
    )
    st.caption("Gratuita su [newsapi.org](https://newsapi.org/register).")

    st.markdown("---")
    st.markdown("### ⚙️ Impostazioni")
    api_url = st.text_input("API base URL", API_URL, help="Endpoint FastAPI /verify, oppure «inprocess» per eseguire tutto dentro Streamlit")
    if api_url.strip() == INPROCESS:
        api_url = INPROCESS + "/verify"

    st.markdown("---")
    st.caption("Fonti disponibili")

    # 🔀 Modalità esclusiva: PDF vs altre fonti
    mode = st.radio(
        "Scegli la modalità",
        options=["Usa PDF", "Usa altre fonti (web)"],
        index=1,
        help="La scelta è esclusiva: o carichi uno o più PDF, oppure usi le altre fonti."
    )

    # ----- Modalità PDF -----
    use_pdf_mode = (mode == "Usa PDF")
    pdf_files = st.file_uploader(
        "📄 Carica uno o più PDF",
        type=["pdf"],
        accept_multiple_files=True,
        disabled=not use_pdf_mode,
        help="Trascina o seleziona uno o più PDF (max 200MB ciascuno)."
    )

    # ----- Modalità web (fonti classiche) -----
    available_sources = fetch_sources_list(api_url)
    use_all = st.checkbox("Usa tutte le fonti", value=True, disabled=use_pdf_mode)
    if use_pdf_mode:
        selected_sources = []  # ignorato in modalità PDF
    else:
        selected_sources = available_sources if use_all else st.multiselect(
            "Seleziona fonti",
            options=available_sources,
            default=available_sources,
            help="Scegli una o più fonti per questa verifica",
            disabled=use_pdf_mode
        )

    # --- Parametri generazione/recupero ---
    n_each = st.slider("Numero di query (PRO/CONTRO)", 1, 5, 2, disabled=use_pdf_mode)
    top_k = st.slider("Top-K risultati", 1, 20, 10, disabled=use_pdf_mode)

    # --- Opzioni avanzate fonti ---
    with st.expander("Opzioni avanzate fonti", expanded=False):
        page_size = st.number_input("NewsAPI: page_size", min_value=1, max_value=100, value=30, step=1, disabled=use_pdf_mode)
        wikipedia_limit = st.number_input("Wikipedia: limiti per query", min_value=1, max_value=100, value=30, step=1, disabled=use_pdf_mode)
        no_content = False  
    
    st.markdown("---")
    if st.button("🗑️ Reset DB", use_container_width=True):
        try:
            reset_url = (api_url or DEFAULT_API).replace("/verify", "/reset")
            r = _http("POST", reset_url, timeout=20)
            r.raise_for_status()
            data = r.json()
            st.success(
                f"Reset completato ✅  Articoli eliminati: {data.get('articles_deleted',0)} • "
                f"Chunks eliminati: {data.get('chunks_deleted',0)}"
            )
        except Exception as e:
            st.error(f"Reset fallito: {e}")

    if st.button("🔎 Test connessione", use_container_width=True):
        try:
            r = _http("GET", (api_url or DEFAULT_API).replace("/verify", "/"), timeout=8)
            st.success(f"Backend online (HTTP {r.status_code})")
        except Exception as e:
            st.error(f"Backend non raggiungibile: {e}")

# ===================== MAIN =====================
st.markdown('<div class="headline">🔎 Fact-Checker</div>', unsafe_allow_html=True)
st.markdown('<div class="kicker">Scrivi la claim da verificare. Scegli se usare PDF oppure altre fonti nella barra laterale.</div>', unsafe_allow_html=True)

claim = st.text_area(
    "✍️ Scrivi la claim da verificare",
    height=140,
    label_visibility="collapsed",
    placeholder="Es. «La terra è piatta»"
)

# bottone centrato
col_btn = st.columns([1,2,1])[1]
go = col_btn.button("Verifica", type="primary", use_container_width=True)

if go:
    if not claim.strip():
        st.warning("Inserisci una claim.")
        st.stop()

    # ====== MODALITÀ PDF ======
    if use_pdf_mode:
        if not pdf_files:
            st.warning("Carica almeno un PDF.")
            st.stop()

        all_pdf_results = []
        for i, pdf in enumerate(pdf_files, start=1):
            with st.spinner(f"Analisi PDF {i}/{len(pdf_files)} in corso…"):
                try:
                    res = call_backend_pdf(api_url or DEFAULT_API, claim.strip(), pdf)
                    # Annotazione comoda per UI multi-pdf
                    res["_filename"] = pdf.name
                    all_pdf_results.append(res)
                except Exception as e:
                    st.error(f"Errore verso il backend (PDF: {pdf.name}): {e}")
                    st.stop()

        st.markdown(f"### Risultati per: *{claim.strip()}*")
        st.markdown("**Fonti selezionate:** " + " ".join([f"<span class='badge'>pdf</span>"]), unsafe_allow_html=True)

        # Mostra risultati per ogni PDF
        for res in all_pdf_results:
            st.markdown(f"#### 📄 {res.get('_filename', 'PDF')}")

            verdict = (res.get("verdict") or "INSUFFICIENTE").upper()
            pill_color = {"VERO": "#16a34a", "FALSO": "#dc2626", "INSUFFICIENTE": "#6b7280"}.get(verdict, "#6b7280")
            st.markdown(
                f"""
                <div style="margin:6px 0 12px 0;">
                  <span style="display:inline-block;padding:6px 12px;border-radius:999px;background:{pill_color};color:white;font-weight:700;letter-spacing:.5px;">{verdict}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

            # >>> CONFIDENCE (PDF)
            conf = float(res.get("confidence", 0.0))
            st.write(f"**Confidenza:** {conf:.1f}%")
            try:
                st.progress(min(max(conf/100.0, 0.0), 1.0))
            except Exception:
                pass

            exp = (res.get("explanation") or "").strip()
            if exp:
                st.markdown("**Spiegazione**")
                st.write(exp)

            highlights = res.get("highlights", []) or []
            if highlights:
                st.markdown("**Estratti citati**")
                for h in highlights:
                    src_title = h.get("source_title") or ""
                    src_url = h.get("source_url") or "#"
                    link_url = h.get("anchor_url") or src_url
                    stance = (h.get("stance") or "").upper()
                    snippet = (h.get("snippet") or "").strip()
                    st.markdown(f"> {snippet}\n\n*Fonte:* [{src_title}]({link_url}) • *Stance:* `{stance}`")

            st.markdown("---")

        # Export combinato (PDF) — include confidenze per ciascun PDF
        st.download_button(
            "⬇️ Scarica risultati PDF (JSON)",
            data=json.dumps(all_pdf_results, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="factcheck_pdf_risultati.json",
            mime="application/json",
            use_container_width=True
        )

    # ====== MODALITÀ WEB (altre fonti) ======
    else:
        sources_payload = ["all"] if use_all else (selected_sources or [])
        if not sources_payload:
            st.warning("Seleziona almeno una fonte oppure attiva 'Usa tutte le fonti'.")
            st.stop()

        payload = {
            "claim": claim.strip(),
            "n_each": int(n_each),
            "top_k": int(top_k),
            "sources": sources_payload,
            "lang": "it",
            "page_size": int(page_size),
            "wikipedia_limit": int(wikipedia_limit),
            "no_content": bool(no_content),
        }

        with st.spinner("Interrogo le fonti…"):
            try:
                data = call_backend(api_url or DEFAULT_API, payload)
            except Exception as e:
                st.error(f"Errore verso il backend: {e}")
                st.stop()

        st.markdown(f"### Risultati per: *{data.get('claim', claim)}*")

        shown_sources = sources_payload if sources_payload != ["all"] else fetch_sources_list(api_url)
        st.markdown("**Fonti selezionate:** " + " ".join([f"<span class='badge'>{s}</span>" for s in shown_sources]), unsafe_allow_html=True)

        verdict = (data.get("verdict") or "INSUFFICIENTE").upper()
        pill_color = {"VERO": "#16a34a", "FALSO": "#dc2626", "INSUFFICIENTE": "#6b7280"}.get(verdict, "#6b7280")
        st.markdown(
            f"""
            <div style="margin:6px 0 16px 0; text-align:center;">
              <span style="
                display:inline-block;padding:6px 12px;border-radius:999px;
                background:{pill_color};color:white;font-weight:700;letter-spacing:.5px;">
                {verdict}
              </span>
            </div>
            """,
            unsafe_allow_html=True
        )

        # >>> CONFIDENCE (WEB)
        conf = float(data.get("confidence", 0.0))
        st.write(f"**Confidenza:** {conf:.1f}%")
        try:
            st.progress(min(max(conf/100.0, 0.0), 1.0))
        except Exception:
            pass

        exp = (data.get("explanation") or "").strip()
        if exp:
            st.markdown("#### Spiegazione")
            st.write(exp)

        highlights = data.get("highlights", []) or []
        if highlights:
            st.markdown("#### Estratti citati")
            for h in highlights:
                src_title = h.get("source_title") or ""
                src_url = h.get("source_url") or "#"
                link_url = h.get("anchor_url") or src_url
                stance = (h.get("stance") or "").upper()
                snippet = (h.get("snippet") or "").strip()
                st.markdown(f"> {snippet}\n\n*Fonte:* [{src_title}]({link_url}) • *Stance:* `{stance}`")
            st.markdown("---")

        st.markdown("### Articoli trovati")
        arts = data.get("articles", [])[: int(data.get("used_top_k") or 0) or int(top_k)]
        if not arts:
            st.info("Nessun articolo trovato o fonti non disponibili.")
        else:
            qs = data.get("queries", [])
            if qs:
                st.markdown(" ".join([f"<span class='badge'>{q}</span>" for q in qs]), unsafe_allow_html=True)

            export_payload = {
                "claim": data.get("claim", claim),
                "verdict": verdict,
                "explanation": exp,
                "confidence": conf,                  # <<< include confidenza nell’export
                "queries": qs,
                "highlights": highlights,
                "articles": arts,
                "used_top_k": data.get("used_top_k")
            }
            st.download_button(
                "⬇️ Scarica risultati (JSON)",
                data=json.dumps(export_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="factcheck_risultati.json",
                mime="application/json",
                use_container_width=True
            )

            col1, col2 = st.columns(2, gap="large")
            for i, art in enumerate(arts):
                box = col1 if i % 2 == 0 else col2
                title = art.get("title") or "(senza titolo)"
                url = art.get("url") or "#"
                source = art.get("source") or "sconosciuta"
                text = (art.get("text") or "").strip()
                preview = (text[:1200] + "…") if len(text) > 1200 else text

                box.markdown(
                    f"""
                    <div class="article">
                        <div class="title"><a href="{url}" target="_blank">{title}</a></div>
                        <div class="source">{source}</div>
                        <div class="text">{preview if preview else "<i>(nessun estratto disponibile)</i>"}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
