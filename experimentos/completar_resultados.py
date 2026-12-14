"""Completa resultados.csv.gz con los tickers que faltan. Yahoo deja de responder a la página de resultados sin
dar error: si salen 15 vacíos seguidos se espera y se repiten."""
import os
import sys
import time

import pandas as pd
import yfinance as yf

sal = sys.argv[1]
ruta = os.path.join("docs/experimentos/descargar_externos_hist", "resultados.csv.gz")
viejo = pd.read_csv(ruta)
a = pd.read_csv("universos/amplio.csv", dtype=str)
pend = [t for t in sorted(a.ticker) if t not in set(viejo.ticker) and not t.endswith(".AX")]
print(f"pendientes {len(pend)}", flush=True)
nuevos, vacios, cola, espera = [], 0, list(pend), 60
intentos = {}
t0 = time.time()
while cola and time.time() - t0 < 3.3 * 3600:
    t = cola.pop(0)
    try:
        ed = yf.Ticker(t).get_earnings_dates(limit=100)
    except Exception:
        ed = None
    if ed is not None and len(ed):
        ed = ed.reset_index()
        ed = ed.iloc[:, :4]
        ed.columns = ["fecha", "eps_estimado", "eps_real", "sorpresa_pct"]
        ed["ticker"] = t
        nuevos.append(ed)
        vacios, espera = 0, 60
    else:
        vacios += 1
        intentos[t] = intentos.get(t, 0) + 1
        if intentos[t] < 3:
            cola.append(t)
        if vacios >= 15:
            print(f"  15 vacíos seguidos ({len(nuevos)} nuevos, quedan {len(cola)}); espera {espera} s", flush=True)
            time.sleep(espera)
            espera = min(espera * 2, 900)
            vacios = 0
    time.sleep(1.0)
    if len(nuevos) % 50 == 0 and nuevos:
        pass
r = pd.concat([viejo] + [x[viejo.columns] for x in nuevos]) if nuevos else viejo
r.to_csv(ruta, index=False)
print(f"tickers con resultados: {r.ticker.nunique()} (+{len(nuevos)})")
r["pais"] = r.ticker.str.extract(r"\.([A-Z]+)$")[0].fillna("US")
print(r.groupby("pais").ticker.nunique().to_string())
