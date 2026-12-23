"""Deshace las tres ventas a 0 € del 21-12-2026 en pequenas_azar y pequenas_azar_kronos.

Yahoo dio precio 0 a 0AAR.IL, 0ABF.IL y 0SKN.IL en las barras; ese mismo día su ficha daba 13,04 €, 37,35 € y 62,90 CHF
(estado/externos/analistas.csv, 22-12). Se recuperan las posiciones tal como estaban el 18-12 (commit 8b97fc8), se
devuelven las comisiones y se valoran los días 21 y 22 con esos precios (franco suizo a 1,0739 €, el cambio que sale
de los precios del 17-12 guardados por Kronos). Uso: python experimentos/reparar_2026_12_21.py"""
import json, os, subprocess, sys
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)
sys.path.insert(0, RAIZ)
PRECIOS = {"0AAR.IL": 13.04, "0ABF.IL": 37.35, "0SKN.IL": 62.90 * 1.0739}
antes = json.loads(subprocess.check_output(["git", "show", "8b97fc8:estado/estado.json"]))
s = json.load(open("estado/estado.json", encoding="utf-8"))
for n in ("pequenas_azar", "pequenas_azar_kronos"):
    e = s[n]
    malas = [o for o in e["operaciones"] if o["fecha"] == "2026-12-21" and o["ticker"] in PRECIOS and o["precio"] == 0]
    if len(malas) != 3:
        raise SystemExit(f"{n}: ya reparado o distinto de lo esperado ({len(malas)} ventas a 0)")
    e["operaciones"] = [o for o in e["operaciones"] if o not in malas]
    e["efectivo"] += sum(o["comision"] for o in malas)
    suma = sum(o["comision"] for o in malas)
    for t, px in PRECIOS.items():
        e["posiciones"][t] = dict(antes[n]["posiciones"][t], ultimo=px)
        e["vendidas"].pop(t, None)
        suma += e["posiciones"][t]["acciones"] * px
    for h in e["historial"]:
        if h[0] >= "2026-12-21":
            h[1] = round(h[1] + suma, 2)
    print(n, e["historial"][-3:])
json.dump(s, open("estado/estado.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
from bolsa import informe
informe.exportar_csv(s, "estado")
