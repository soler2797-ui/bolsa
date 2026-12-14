"""Prueba de la simulación diaria completa antes de unir la rama a main.

Llama a ejecutar.diario sobre el estado/ del runner (no se sube) dos veces: primero con los precios cortados
dos sesiones antes del final (las estrategias nuevas deciden) y luego con todos (compran en la apertura).
Guarda en la carpeta de salida el informe, los tiempos, la cobertura de precios y un resumen de estado/externos.
"""
import copy, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import config
import ejecutar
from bolsa import informe

sal = os.path.abspath(sys.argv[1])
os.makedirs(sal, exist_ok=True)
RAIZ = ejecutar.RAIZ

# el informe se escribe en la carpeta de salida, no en docs/index.html
generar = informe.generar
informe.generar = lambda est, desc, nom, ruta, *a, **k: generar(est, desc, nom, os.path.join(sal, "index.html"), *a, **k)

def cortar(m, hasta):
    c = copy.copy(m)
    for k, v in vars(m).items():
        if isinstance(v, pd.DataFrame) and isinstance(v.index, pd.DatetimeIndex):
            setattr(c, k, v.loc[:hasta])
    c.fechas = m.fechas[m.fechas <= hasta]
    c._ind = {}
    return c

antes = json.load(open(os.path.join(RAIZ, "estado", "estado.json"), encoding="utf-8"))
t0 = time.time()
univ, estrategias, m = ejecutar.preparar(True)
t_desc = time.time() - t0
necesarios = sorted({t for e in estrategias for t in e.tickers_necesarios()})
ultimo = m.close.index[-1]
con_precio = m.close.iloc[-5:].notna().any()
print(f"Descarga: {t_desc:.0f} s; {len(necesarios)} valores pedidos, {len(m.tickers)} con datos, "
      f"{int(con_precio.sum())} con precio en las 5 últimas sesiones; última fecha {ultimo.date()}")
amplio = [t for t in univ.get("amplio", []) if t in m.close.columns]
print(f"Universo amplio: {len(univ.get('amplio', []))} valores, {len(amplio)} descargados")

corte = m.fechas[-3]
t1 = time.time()
ejecutar.diario(mercado=cortar(m, corte))
t_dia1 = time.time() - t1
t2 = time.time()
estados = ejecutar.diario(mercado=m)
t_dia2 = time.time() - t2
print(f"Diaria con precios hasta {corte.date()}: {t_dia1:.0f} s; con todos: {t_dia2:.0f} s; total {time.time() - t0:.0f} s")

nuevas = [n for n in estados if n not in antes]
print("Estrategias nuevas:", nuevas)
for n in config.ESTRATEGIAS_ACTIVAS:
    e = estados.get(n)
    if not e:
        print(f"{n}: sin estado")
        continue
    pos = e.get("posiciones", {})
    val = e["historial"][-1][1] if e.get("historial") else None
    print(f"{n}: última fecha {e['ultima_fecha']}, {len(pos)} posiciones, valor {val}, "
          f"{len(e.get('operaciones', []))} operaciones" + (" (nueva)" if n in nuevas else ""))

ext = os.path.join(RAIZ, "estado", "externos")
os.makedirs(os.path.join(sal, "externos_muestra"), exist_ok=True)
for f in sorted(os.listdir(ext)) if os.path.isdir(ext) else []:
    df = pd.read_csv(os.path.join(ext, f))
    print(f"externos/{f}: {len(df)} filas, columnas {df.columns.tolist()}")
    df.tail(30).to_csv(os.path.join(sal, "externos_muestra", f), index=False)
html = open(os.path.join(sal, "index.html"), encoding="utf-8").read()
print("Informe:", len(html), "caracteres; sección externa:", "Información externa de las posiciones" in html)
json.dump({"descarga_s": t_desc, "diaria1_s": t_dia1, "diaria2_s": t_dia2, "total_s": time.time() - t0},
          open(os.path.join(sal, "tiempos.json"), "w"))
