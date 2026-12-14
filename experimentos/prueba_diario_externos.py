"""Prueba del registro diario de información externa con precios reales (no toca estado/)."""
import json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import ejecutar
from bolsa import externos

sal = sys.argv[1]
os.makedirs(sal, exist_ok=True)
t0 = time.time()
univ, estrategias, m = ejecutar.preparar(True)
estados = json.load(open("estado/estado.json", encoding="utf-8"))
carpeta = os.path.join(sal, "estado_prueba")
externos.actualizar(carpeta, estados, estrategias, m, univ)
for f in os.listdir(os.path.join(carpeta, "externos")):
    df = pd.read_csv(os.path.join(carpeta, "externos", f))
    print(f, len(df), df.columns.tolist())
    print(df.head(8).to_string()[:2500])
sen = externos.Senales(carpeta, univ["sector_amplio"])
d = m.fechas[-1]
cands = [t for t in externos.interesantes(estados, estrategias, m, d)]
desc = {t: sen.descarta(t, pd.Timestamp.today().normalize()) for t in cands}
print("descartadas:", {t: v for t, v in desc.items() if v})
open(os.path.join(sal, "senales.html"), "w").write(externos.html_senales(carpeta, estados, univ["sector_amplio"], univ["nombres"]))
print(f"Total {time.time() - t0:.0f} s")
