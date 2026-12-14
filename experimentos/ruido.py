"""Cuánto ruido hay en un backtest y si las mejoras encontradas lo superan.

Motivo (diagnóstico del 14-12-2026): dos descargas de Yahoo dan tipos de cambio distintos en el cuarto decimal; eso
cambia el orden de candidatas casi empatadas, una compra distinta lleva a otra trayectoria y la rentabilidad media de
20 inicios de puntuación cambia 2-4 puntos al año. Los 20 inicios no lo promedian porque están muy correlacionados.

Reglas fijadas antes de ver resultados:
- Réplicas: semilla 0 sin perturbar; semillas 1 a 4 multiplican cada día y acción el ratio de precios del momentum
  12-1 (1 + mom) y la volatilidad de 252 sesiones por (1 + e), e normal con desviación 0,0005 (del orden de las
  diferencias de tipo de cambio observadas). Los precios con los que se opera no cambian.
- 10 inicios (2016-01-01 más 0, 6, ..., 54 sesiones) x 5 semillas = 50 casos por configuración, todos en la misma
  ejecución (mismos datos).
- Comparaciones (diferencia de nota 2016-21 emparejada por inicio y semilla; también se dan 2022-25 y 2026):
    puntuación: sorpresa frente a base; control de sorpresa frente a base; stops 25/15 y 25/10 frente a 20/10
      (con filtro de sorpresa)
    momentum: bajadas frente a base; control de bajadas frente a base; stops 40/20 frente a 20/10 (con bajadas)
- Una diferencia es real si la media es mayor que 1 punto y mayor que 2 errores típicos, calculando el error típico
  con las 5 semillas como réplicas independientes (media de cada semilla sobre los 10 inicios).

Uso: RUIDO=puntuacion python experimentos/ruido.py carpeta_salida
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

CONFIGS = {  # nombre: (filtros, desplazada, stop fase 1, stop fase 2)
    "puntuacion": {"base": ([], False, 0.20, 0.10), "sorpresa": (["sorpresa"], False, 0.20, 0.10),
                   "control_sorpresa": (["sorpresa"], True, 0.20, 0.10),
                   "sorpresa_25_15": (["sorpresa"], False, 0.25, 0.15),
                   "sorpresa_25_10": (["sorpresa"], False, 0.25, 0.10)},
    "momentum": {"base": ([], False, 0.20, 0.10), "bajadas": (["bajadas"], False, 0.20, 0.10),
                 "control_bajadas": (["bajadas"], True, 0.20, 0.10),
                 "bajadas_40_20": (["bajadas"], False, 0.40, 0.20)},
}
COMPARAR = {
    "puntuacion": [("sorpresa", "base"), ("control_sorpresa", "base"), ("sorpresa_25_15", "sorpresa"),
                   ("sorpresa_25_10", "sorpresa")],
    "momentum": [("bajadas", "base"), ("control_bajadas", "base"), ("bajadas_40_20", "bajadas")],
}
SEMILLAS = 5
SIGMA = 0.0005
PERIODOS = [("2016-21", None, "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"), ("2026", "2025-12-31", None)]


def main(sal):
    t0 = time.time()
    base = os.environ.get("RUIDO", "puntuacion")
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    sen = preparar_senales(m)
    orig = {k: m.ind(k).copy() for k in ("mom12_1", "volat252")}
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    filas = []
    for semilla in range(SEMILLAS):
        if semilla:
            rng = np.random.default_rng(semilla)
            sh = orig["mom12_1"].shape
            m._ind["mom12_1"] = (1 + orig["mom12_1"]) * (1 + rng.normal(0, SIGMA, sh)) - 1
            m._ind["volat252"] = orig["volat252"] * (1 + rng.normal(0, SIGMA, sh))
        else:
            m._ind.update({k: v.copy() for k, v in orig.items()})
        for k in range(10):
            for conf, (filtros, desp, s1, s2) in CONFIGS[base].items():
                config.STOP_INICIAL, config.STOP_FASE2 = s1, s2
                e = estrategia_filtrada(univ, base, filtros, sen, desp)
                est = nuevo_estado(conf)
                for d in fechas[fechas >= fechas[6 * k]]:
                    procesar_dia(est, e, d, m)
                s = pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})
                f = dict(config=conf, semilla=semilla, inicio=k, r_total=anual(s), dd_total=caida(s))
                for et, a, b in PERIODOS:
                    x = s[(s.index >= (a or "1900")) & (s.index <= (b or "2100"))]
                    f[f"r_{et}"] = anual(x) if et != "2026" else 100 * (x.iloc[-1] / x.iloc[0] - 1)
                    f[f"dd_{et}"] = caida(x)
                f["nota_2016_21"] = f["r_2016-21"] + 0.3 * f["dd_2016-21"]
                filas.append(f)
            print(f"semilla {semilla} inicio {k} hecho ({(time.time() - t0) / 60:.0f} min)", flush=True)
            pd.DataFrame(filas).to_csv(os.path.join(sal, "por_caso.csv"), index=False)
    config.STOP_INICIAL, config.STOP_FASE2 = 0.20, 0.10
    df = pd.DataFrame(filas)
    cols = ["r_total", "dd_total", "nota_2016_21", "r_2022-25", "r_2026"]
    print("\nMedias de 50 casos (desviación entre casos):")
    print(df.groupby("config")[cols].agg(["mean", "std"]).round(1).to_string())
    print("\nMedia por semilla (nota 2016-21):")
    print(df.pivot_table(index="config", columns="semilla", values="nota_2016_21").round(1).to_string())
    print("\nComparaciones (diferencia emparejada; error típico entre semillas):")
    res = []
    for a, b in COMPARAR[base]:
        x = df[df.config == a].set_index(["semilla", "inicio"])
        y = df[df.config == b].set_index(["semilla", "inicio"])
        fila = dict(comparacion=f"{a} - {b}")
        for c in ["nota_2016_21", "r_2022-25", "r_2026", "r_total", "dd_total"]:
            dif = (x[c] - y[c])
            por_sem = dif.groupby(level=0).mean()
            fila[c] = round(dif.mean(), 2)
            fila[f"et_{c}"] = round(por_sem.std(ddof=1) / np.sqrt(len(por_sem)), 2)
        fila["real"] = fila["nota_2016_21"] > 1 and fila["nota_2016_21"] > 2 * fila["et_nota_2016_21"]
        res.append(fila)
        print(f"  {fila['comparacion']}: nota {fila['nota_2016_21']:+.1f} (et {fila['et_nota_2016_21']:.1f}), "
              f"2022-25 {fila['r_2022-25']:+.1f} (et {fila['et_r_2022-25']:.1f}), 2026 {fila['r_2026']:+.1f}, "
              f"2016-26 {fila['r_total']:+.1f}, caída {fila['dd_total']:+.1f}; real: {fila['real']}")
    pd.DataFrame(res).to_csv(os.path.join(sal, "comparaciones.csv"), index=False)
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
