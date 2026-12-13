"""Momentum, semáforo y reserva con el universo amplio (pertenencia histórica), 2016 hasta hoy, 20 fechas de inicio.

Uso: python experimentos/semaforo_amplio.py carpeta_salida
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import ejecutar  # noqa: E402
from bolsa.estrategias import crear_estrategias  # noqa: E402
from bolsa.motor import nuevo_estado, procesar_dia  # noqa: E402

NOMBRES = ["momentum_amplio", "momentum_semaforo_amplio", "momentum_reserva_amplio"]
PERIODOS = [("2016-21", "2016-01-01", "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"),
            ("2026", "2025-12-31", "2100-01-01")]


def main(sal):
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = list(NOMBRES)
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    curvas = {}
    for k in range(20):
        inicio = fechas[3 * k]
        for e in crear_estrategias(univ):
            est = nuevo_estado(e.nombre)
            for d in fechas[fechas >= inicio]:
                procesar_dia(est, e, d, m)
            s = pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})
            curvas[(e.nombre, k)] = s
            pd.DataFrame(est["operaciones"]).assign(inicio=k).to_csv(
                os.path.join(sal, f"operaciones_{e.nombre}.csv"), mode="a", index=False, header=(k == 0))
            print(f"inicio {k} {inicio.date()} {e.nombre}: {s.iloc[-1]:,.0f} €", flush=True)
    df = pd.DataFrame({f"{n}|{k}": s for (n, k), s in curvas.items()})
    df.to_csv(os.path.join(sal, "curvas.csv.gz"))
    filas = []
    for (n, k), s in curvas.items():
        f = dict(estrategia=n, inicio=k)
        for et, a, b in PERIODOS:
            x = s[(s.index >= a) & (s.index <= b)].dropna()
            if a == "2016-01-01":
                x = s[s.index <= b].dropna()
            anios = (x.index[-1] - x.index[0]).days / 365.25
            f[f"r_{et}"] = 100 * ((x.iloc[-1] / x.iloc[0]) ** (1 / anios) - 1) if et != "2026" else 100 * (x.iloc[-1] / x.iloc[0] - 1)
            f[f"dd_{et}"] = 100 * (x / x.cummax() - 1).min()
        for y in range(2016, 2027):
            x = s[s.index.year <= y]
            prev = s[s.index.year < y]
            if len(prev):
                f[str(y)] = 100 * (x.iloc[-1] / prev.iloc[-1] - 1)
        filas.append(f)
    r = pd.DataFrame(filas)
    r.to_csv(os.path.join(sal, "por_inicio.csv"), index=False)
    res = r.drop(columns="inicio").groupby("estrategia").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "resumen.csv"))
    print(res.T.to_string())
    print("ultima fecha", fechas[-1].date())


if __name__ == "__main__":
    main(sys.argv[1])
