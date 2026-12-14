"""Comprueba qué fuentes externas responden desde GitHub Actions y cuánto histórico dan."""
import json, os, sys, time, urllib.request
import pandas as pd
import yfinance as yf

sal = sys.argv[1]
os.makedirs(sal, exist_ok=True)
log = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

UA = {"User-Agent": "Mozilla/5.0 (bolsa-simulador)"}
for url in ["https://trumpstruth.org/feed", "https://trumpstruth.org/",
            "https://truthsocial.com/api/v1/accounts/107780257626128497/statuses?limit=5",
            "https://www.presidency.ucsb.edu/documents/app-attributes/truth-social"]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            txt = r.read().decode("utf-8", "ignore")
        p("OK", url, r.status, len(txt)); open(os.path.join(sal, url.split("/")[2] + ".txt"), "w").write(txt[:20000])
    except Exception as e:
        p("FALLA", url, repr(e)[:200])

for t in ["AAPL", "JPM", "SAN.MC", "SAP.DE", "7203.T", "0700.HK", "005930.KS", "BHP.AX", "RY.TO", "INFY.NS", "AZN.L"]:
    tk = yf.Ticker(t)
    try:
        ed = tk.get_earnings_dates(limit=100)
        n = 0 if ed is None else len(ed)
        p(t, "resultados", n, "desde", None if not n else ed.index.min().date(),
          "con estimación", 0 if not n else int(ed["EPS Estimate"].notna().sum()))
    except Exception as e:
        p(t, "resultados FALLA", repr(e)[:150])
    try:
        ud = tk.get_upgrades_downgrades()
        p(t, "cambios analistas", 0 if ud is None else len(ud), "desde", None if ud is None or not len(ud) else ud.index.min())
    except Exception as e:
        p(t, "cambios FALLA", repr(e)[:150])
    try:
        nw = tk.get_news(count=10)
        p(t, "noticias", len(nw), json.dumps(nw[0])[:300] if nw else "")
    except Exception as e:
        p(t, "noticias FALLA", repr(e)[:150])
    try:
        p(t, "precio objetivo", tk.get_analyst_price_targets())
    except Exception as e:
        p(t, "objetivo FALLA", repr(e)[:150])
    time.sleep(1)

try:
    from transformers import pipeline
    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
    p("FinBERT", clf(["Company beats earnings expectations and raises guidance", "Tariffs on chips will hurt Korea"]))
except Exception as e:
    p("FinBERT FALLA", repr(e)[:300])
open(os.path.join(sal, "log.txt"), "w").write("\n".join(log))
