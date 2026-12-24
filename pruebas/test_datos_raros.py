"""Casos de datos raros de Yahoo que han fallado (o podían fallar) en la simulación diaria.
Uso: python pruebas/test_datos_raros.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bolsa.datos import Mercado  # noqa: E402
from bolsa.motor import ajustar_splits, nuevo_estado, procesar_dia  # noqa: E402


class E:
    usa_stop = True

    def al_cierre(self, est, d, m):
        if str(d.date()) == "2026-12-14" and not est["operaciones"]:
            return [dict(accion="comprar", ticker="A.MC", importe=1000)]


def mercado(px, split=None, t="A.MC"):
    f = pd.bdate_range("2026-12-14", periods=len(px))
    c = pd.DataFrame({t: px}, index=f, dtype=float)
    s = c * 0
    s = s.fillna(0)
    if split:
        s.iloc[split[0], 0] = split[1]
    return Mercado(dict(open=c.copy(), high=c.copy(), low=c.copy(), close=c.copy(), volume=c * 0 + 1, div=s * 0, split=s),
                   pd.DataFrame())


def noche(est, m, hasta):
    """Una ejecución de la diaria: procesa los días nuevos hasta `hasta` (índice)."""
    ajustar_splits(est, m)
    fs = m.fechas[:hasta + 1]
    for d in fs[fs > pd.Timestamp(est["ultima_fecha"] or "2000-01-01")]:
        procesar_dia(est, E(), d, m)
    ajustar_splits(est, m, solo_marcar=True)


def ventas(est):
    return [o for o in est["operaciones"] if o["tipo"] == "venta"]


def comprado():
    est = nuevo_estado("x")
    noche(est, mercado([90, 90, 90]), 2)
    assert "A.MC" in est["posiciones"]
    return est


# split 3:1 el día 4: la noche del día 3 Yahoo ya da la barra del 4 y todo el histórico ajustado
est = comprado()
m = mercado([30] * 5, (4, 3))
noche(est, m, 3)
noche(est, m, 4)
noche(est, mercado([30] * 6, (4, 3)), 5)
assert not ventas(est) and {h[1] for h in est["historial"][1:]} == {9998.0}, est["historial"]
assert est["posiciones"]["A.MC"]["acciones"] == 33
# dos días en una ejecución, split en el segundo
est = comprado()
noche(est, mercado([30] * 5, (4, 3)), 4)
assert not ventas(est) and est["historial"][-1][1] == 9998.0
# comprada la misma noche en que ya se ve el split de mañana: precio ya ajustado, no se toca
est = nuevo_estado("x")
m = mercado([30] * 4, (3, 3))
noche(est, m, 2)
noche(est, m, 3)
assert est["posiciones"]["A.MC"]["acciones"] == 33 and est["historial"][-1][1] == 9998.0
# precio 0
est = comprado()
noche(est, mercado([90, 90, 90, 0, 90]), 4)
assert not ventas(est) and est["historial"][-1][1] == 9998.0 and est["historial"][-2][1] == 9998.0
# descarga vacía de una acción en cartera: vale el último precio conocido
est = nuevo_estado("x")
noche(est, mercado([90, 90, 100]), 2)
noche(est, mercado([np.nan] * 4), 3)
assert est["historial"][-1][1] == est["historial"][-2][1]
# acción que ya no viene en la descarga
est = comprado()
noche(est, mercado([90] * 4, t="B.MC"), 3)
assert "A.MC" in est["posiciones"] and est["historial"][-1][1] == 9998.0
# un stop de verdad sigue saltando
est = comprado()
noche(est, mercado([90, 90, 90, 60]), 3)
assert len(ventas(est)) == 1 and ventas(est)[0]["precio"] == 60


# días incompletos: Yahoo sin Europa o sin América en el último día; festivos; días ya completos
def cobertura(vacios, n=12):
    from bolsa.control import quitar_incompletos
    f = pd.bdate_range("2026-12-14", periods=n)
    ts = [f"E{i}.PA" for i in range(6)] + [f"U{i}" for i in range(6)] + [f"J{i}.T" for i in range(6)]
    c = pd.DataFrame(10.0, index=f, columns=ts)
    for i, letra in vacios:
        c.loc[f[i], [t for t in ts if t[0] == letra]] = np.nan
    m = type("M", (), dict(close=c, fechas=f))
    return len(quitar_incompletos(m, f)[0])


assert cobertura([]) == 12
assert cobertura([(11, "E")]) == 11 and cobertura([(11, "U")]) == 11      # falta una región el último día
assert cobertura([(9, "E")]) == 12                                         # festivo pasado
assert cobertura([(10, "E"), (11, "E")]) == 10                             # festivo y último día sin datos
assert cobertura([(11, "J")]) == 12                                        # Asia cerrada: no bloquea

# cierre parado fuera del rango del día
m = mercado([13.04] * 3)
x = pd.DataFrame({"A.MC": [14.7, 14.8, 14.9]}, index=m.fechas)
m = Mercado(dict(open=x, high=x + 0.1, low=x, close=x * 0 + 13.04, volume=x, div=x * 0, split=x * 0), pd.DataFrame())
assert list(m.close["A.MC"]) == [14.7, 14.8, 14.9]

# una empresa, una cotización; y titulares de un banco como analista
from bolsa.externos import como_analista  # noqa: E402
from bolsa.universos import sin_repetidas  # noqa: E402
p = pd.DataFrame(dict(ticker=["ICOS.MI", "0AAR.IL", "CRCT", "398.F", "ARIS.MI"],
                      nombre=["INTERCOS", "INTERCOS SPA", "Cricut, Inc.", "Cricut Inc.   R", "ARISTON HOLDING"]))
assert list(sin_repetidas(p).ticker) == ["ICOS.MI", "CRCT", "ARIS.MI"]
assert como_analista("0005.HK", "HSBC upgrades AstraZeneca") and not como_analista("0005.HK", "HSBC upgraded to Buy")
print("Todo bien")
