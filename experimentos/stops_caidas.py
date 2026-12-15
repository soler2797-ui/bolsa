"""Caídas de puntuación fija y puntuación con sorpresa con tres stops (pedido de Jose, 15-12-2026).

Configuraciones (misma ejecución, mismos datos): puntuación sin filtro y con filtro de sorpresa, cada una con stops
20/10 (actual), 25/15 y 25/10. 10 inicios (2016-01-01 más 0, 6, ..., 54 sesiones) x 3 réplicas (semilla 0 sin
perturbar; 1 y 2 con la perturbación de experimentos/ruido.py) = 30 casos por configuración, de 2016 a hoy.
Medidas por caso: caída máxima 2016-26, 2016-21, 2022-25 y 2026; caída máxima hasta el 31-03-2026; porcentaje de
semanas más de un 20 % por debajo del máximo; caída más larga (sesiones desde un máximo hasta recuperarlo);
rentabilidad anual 2016-26. Se guardan las curvas para dibujarlas.

Uso: python experimentos/stops_caidas.py carpeta_salida
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import ejecutar  # noqa: E402
from bolsa.motor import nuevo_estado, procesar_dia  # noqa: E402
from combinar import estrategia_filtrada  # noqa: E402
from puntuacion_busqueda import anual, caida, indicadores_extra  # noqa: E402
from puntuacion_yahoo import preparar_senales  # noqa: E402

CONFIGS = {f"{n}_{a}_{b}": (f, a / 100, b / 100) for n, f in (("fija", []), ("sorpresa", ["sorpresa"]))
           for a, b in ((20, 10), (25, 15), (25, 10))}
SEMILLAS = 3
SIGMA = 0.0005


def larga(s):
    pico, ini, mejor = s.iloc[0], 0, 0
    for i, v in enumerate(s.values):
        if v >= pico:
            mejor = max(mejor, i - ini)
            pico, ini = v, i
    return max(mejor, len(s) - 1 - ini)


def main(sal):
    t0 = time.time()
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    sen = preparar_senales(m)
    orig = {k: m.ind(k).copy() for k in ("mom12_1", "volat252")}
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    filas, curvas = [], {}
    for semilla in range(SEMILLAS):
        if semilla:
            rng = np.random.default_rng(semilla)
            sh = orig["mom12_1"].shape
            m._ind["mom12_1"] = (1 + orig["mom12_1"]) * (1 + rng.normal(0, SIGMA, sh)) - 1
            m._ind["volat252"] = orig["volat252"] * (1 + rng.normal(0, SIGMA, sh))
        else:
            m._ind.update({k: v.copy() for k, v in orig.items()})
        for k in range(10):
            for conf, (filtros, s1, s2) in CONFIGS.items():
                config.STOP_INICIAL, config.STOP_FASE2 = s1, s2
                e = estrategia_filtrada(univ, "puntuacion", filtros, sen, False)
                est = nuevo_estado(conf)
                for d in fechas[fechas >= fechas[6 * k]]:
                    procesar_dia(est, e, d, m)
                s = pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})
                curvas[f"{conf}|{semilla}|{k}"] = s
                dd = s / s.cummax() - 1
                f = dict(config=conf, semilla=semilla, inicio=k, r_total=anual(s), dd_total=caida(s),
                         dd_hasta_marzo26=caida(s[s.index <= "2026-03-31"]),
                         dd_2016_21=caida(s[s.index <= "2021-12-31"]),
                         dd_2022_25=caida(s[(s.index > "2021-12-31") & (s.index <= "2025-12-31")]),
                         dd_2026=caida(s[s.index > "2025-12-31"]),
                         pct_bajo_20=100 * float((dd < -0.20).mean()), caida_mas_larga=larga(s))
                filas.append(f)
            print(f"semilla {semilla} inicio {k} hecho ({(time.time() - t0) / 60:.0f} min)", flush=True)
            pd.DataFrame(filas).to_csv(os.path.join(sal, "por_caso.csv"), index=False)
    config.STOP_INICIAL, config.STOP_FASE2 = 0.20, 0.10
    pd.DataFrame(curvas).resample("W-FRI").last().to_csv(os.path.join(sal, "curvas_semanales.csv.gz"))
    df = pd.DataFrame(filas)
    res = df.drop(columns=["semilla", "inicio"]).groupby("config").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "resumen.csv"))
    print(res.T.to_string())
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
