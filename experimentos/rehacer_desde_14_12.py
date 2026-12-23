"""Rehace la diaria a partir del 14-12-2026 (estado del commit a496b41, el último con todos los precios).

Del 15 al 22-12 la diaria procesó días con las barras de Europa o de EE. UU. vacías, y el 21-12 vendió a 0 € tres
valores de pequenas_azar. Uso: python experimentos/rehacer_desde_14_12.py carpeta_salida"""
import datetime as dt, json, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import ejecutar
from bolsa import control, informe, universos

sal = os.path.abspath(sys.argv[1])
os.makedirs(sal, exist_ok=True)
git = lambda c: json.loads(subprocess.check_output(["git", "show", f"{c}:estado/estado.json"]))  # noqa: E731
tmp = os.path.join(tempfile.mkdtemp(), "estado")
shutil.copytree(os.path.join(ejecutar.RAIZ, "estado"), tmp)
json.dump(git("a496b41"), open(os.path.join(tmp, "estado.json"), "w"))
# los días pasados se rehacen con la lista de pequeñas que había; se renueva en la siguiente diaria
open(universos.F_PEQUENAS_FECHA, "w").write(dt.date.today().isoformat())
generar = informe.generar
informe.generar = lambda est, desc, nom, ruta, *a, **k: generar(est, desc, nom, os.path.join(sal, "index.html"), *a, **k)
quitar = control.quitar_incompletos
def ver(m, fechas):
    x = m.close.loc[m.close.index[-9:]].notna().T.groupby(control.region).sum().T
    print("Acciones con precio por región:\n" + x.to_string())
    return quitar(m, fechas)
control.quitar_incompletos = ver
nuevo = ejecutar.diario(carpeta_estado=tmp)
pub = git("d3256ba")
for n, e in nuevo.items():
    p = {h[0]: h[1] for h in pub[n]["historial"]}
    u = e["ultima_fecha"]
    k = lambda x: {(o["fecha"], o["tipo"], o["ticker"]) for o in x["operaciones"] if o["fecha"] <= u}  # noqa: E731
    print(f"{n}: hasta {u} {e['historial'][-1][1]:.0f} €, publicado {p.get(u, float('nan')):.0f} €; "
          f"solo rehecho {sorted(k(e) - k(pub[n]))}; solo publicado {sorted(k(pub[n]) - k(e))}")
shutil.rmtree(os.path.join(sal, "estado"), ignore_errors=True)
shutil.copytree(tmp, os.path.join(sal, "estado"))
