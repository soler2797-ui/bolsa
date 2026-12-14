"""Histórico de Yahoo para el backtest: fechas de resultados con estimación y real, y cambios de recomendación.

Salida (carpeta indicada): resultados.csv.gz (ticker, fecha, eps_estimado, eps_real, sorpresa_pct)
                           cambios_analistas.csv.gz (ticker, fecha, firma, accion, de, a)
                           cobertura.txt
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bolsa.datos import _AvisosYahoo  # noqa: E402


def una(t):
    res, cam = None, None
    for intento in range(4):
        with _AvisosYahoo() as av:
            try:
                tk = yf.Ticker(t)
                ed = tk.get_earnings_dates(limit=100)
                if ed is not None and len(ed):
                    ed = ed.reset_index()
                    ed.columns = ["fecha", "eps_estimado", "eps_real", "sorpresa_pct"][:len(ed.columns)] + list(ed.columns[4:])
                    ed["ticker"] = t
                    res = ed[["ticker", "fecha", "eps_estimado", "eps_real", "sorpresa_pct"]]
                if not t.endswith((".AX", ".NS", ".KS", ".HK", ".T")):
                    ud = tk.get_upgrades_downgrades()
                    if ud is not None and len(ud):
                        ud = ud.reset_index()
                        ud["ticker"] = t
                        cam = ud
                break
            except Exception as e:
                msg = repr(e)
                if "Rate" in msg or "Too Many" in msg:
                    time.sleep(60 * (intento + 1))
                    continue
                break
        if av.limitado:
            time.sleep(60 * (intento + 1))
    return t, res, cam


def main(sal):
    os.makedirs(sal, exist_ok=True)
    a = pd.read_csv("universos/amplio.csv", dtype=str)
    tickers = sorted(a.ticker)
    rs, cs = [], []
    with ThreadPoolExecutor(3) as ex:
        for i, (t, r, c) in enumerate(ex.map(una, tickers)):
            if r is not None:
                rs.append(r)
            if c is not None:
                cs.append(c)
            if i % 100 == 0:
                print(f"{i}/{len(tickers)}: {len(rs)} con resultados, {len(cs)} con cambios", flush=True)
    r = pd.concat(rs) if rs else pd.DataFrame()
    c = pd.concat(cs) if cs else pd.DataFrame()
    r.to_csv(os.path.join(sal, "resultados.csv.gz"), index=False)
    c.to_csv(os.path.join(sal, "cambios_analistas.csv.gz"), index=False)
    lin = [f"tickers {len(tickers)}; con resultados {r.ticker.nunique() if len(r) else 0}; "
           f"con cambios de analistas {c.ticker.nunique() if len(c) else 0}"]
    if len(r):
        r["fecha"] = pd.to_datetime(r.fecha, utc=True, errors="coerce")
        r["pais"] = r.ticker.str.extract(r"\.([A-Z]+)$")[0].fillna("US")
        r["anio"] = r.fecha.dt.year
        x = r[r.eps_estimado.notna() & (r.anio >= 2015)]
        lin.append(x.groupby(["pais", "anio"]).ticker.nunique().unstack().fillna(0).astype(int).to_string())
    open(os.path.join(sal, "cobertura.txt"), "w").write("\n".join(lin))
    print("\n".join(lin))


if __name__ == "__main__":
    main(sys.argv[1])
