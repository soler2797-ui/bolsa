"""Rehace la simulación diaria desde su primer día (12-11-2026) con el corte de fechas corregido.

Trabaja sobre una copia de estado/ y guarda en la carpeta de salida el estado nuevo, los CSV, el informe y un resumen.
Uso: python experimentos/rehacer_diaria.py carpeta_salida
"""
import json, os, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ejecutar
from bolsa import informe

DESDE = "2026-11-12"  # primer día de decisión de la diaria (lanzada el 13-11-2026); con stops 25/15 y 25/10
sal = os.path.abspath(sys.argv[1])
os.makedirs(sal, exist_ok=True)
tmp = os.path.join(tempfile.mkdtemp(), "estado")
shutil.copytree(os.path.join(ejecutar.RAIZ, "estado"), tmp)
generar = informe.generar
informe.generar = lambda est, desc, nom, ruta, *a, **k: generar(est, desc, nom, os.path.join(sal, "index.html"), *a, **k)
t0 = time.time()
estados = ejecutar.diario(carpeta_estado=tmp, rehacer_desde=DESDE)
print(f"Total {time.time() - t0:.0f} s")
for n, e in estados.items():
    h = e["historial"]
    print(f"{n}: {h[0][0]} a {h[-1][0]} ({len(h)} días), {h[-1][1]:,.0f} €, {len(e.get('posiciones', {}))} posiciones, "
          f"{len(e.get('operaciones', []))} operaciones")
shutil.rmtree(os.path.join(sal, "estado"), ignore_errors=True)
shutil.copytree(tmp, os.path.join(sal, "estado"))
