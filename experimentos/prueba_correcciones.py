"""Prueba de las correcciones del 23-12-2026 con datos reales de Yahoo.

1. Repite la noche del 22-12: parte del estado que dejó la diaria anterior (commit d7944fa, hasta el 21-12), procesa el
   22-12 con el código corregido y lo compara con el estado publicado (d3256ba).
2. Mira qué da Yahoo en las barras .IL y en los cambios de recomendación.
Uso: python experimentos/prueba_correcciones.py carpeta_salida"""
import json, os, shutil, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import yfinance as yf
import ejecutar
from bolsa import externos, informe

sal = os.path.abspath(sys.argv[1])
os.makedirs(sal, exist_ok=True)
leer = lambda c: json.loads(subprocess.check_output(["git", "show", f"{c}:estado/estado.json"]))  # noqa: E731
print("yfinance", yf.__version__)
for t in ("0AAR.IL", "0ABF.IL", "0SKN.IL"):
    print(t, yf.Ticker(t).history(period="10d", auto_adjust=False)[["Open", "Low", "Close"]].to_string())
for t in ("NVDA", "AAPL", "JPM", "TSLA"):
    try:
        u = yf.Ticker(t).get_upgrades_downgrades()
        print("último cambio de recomendación", t, u.index.max(), len(u))
    except Exception as e:
        print(t, repr(e))
tmp = os.path.join(tempfile.mkdtemp(), "estado")
shutil.copytree(os.path.join(ejecutar.RAIZ, "estado"), tmp)
json.dump(leer("d7944fa"), open(os.path.join(tmp, "estado.json"), "w"))
generar = informe.generar
informe.generar = lambda est, desc, nom, ruta, *a, **k: generar(est, desc, nom, os.path.join(sal, "index.html"), *a, **k)
inter = externos.interesantes
def interesantes(*a, **k):
    ts = inter(*a, **k)
    print("Candidatas y posiciones por mercado:", pd.Series([t.rsplit(".", 1)[1] if "." in t else "US" for t in ts]).value_counts().to_dict())
    return ts
externos.interesantes = interesantes
t0 = time.time()
nuevo = ejecutar.diario(carpeta_estado=tmp)
print(f"Diaria: {time.time() - t0:.0f} s")
pub = leer("d3256ba")
for n, e in nuevo.items():
    p = pub[n]
    clave = lambda x: [(o["fecha"], o["tipo"], o["ticker"], o["acciones"]) for o in x["operaciones"]]  # noqa: E731
    print(f"{n}: {e['ultima_fecha']} {e['historial'][-1][1]:.2f} publicado {p['historial'][-1][1]:.2f} "
          f"dif {e['historial'][-1][1] - p['historial'][-1][1]:+.2f}; mismas operaciones: {clave(e) == clave(p)}; "
          f"mismas posiciones: {set(e['posiciones']) == set(p['posiciones'])}")
print(subprocess.check_output(["git", "status", "--short", "universos"]).decode())
