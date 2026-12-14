"""Combinaciones de lo que ha pasado la comprobación: filtros de Yahoo con histórico + reglas de cartera.

Reglas fijadas antes de ver resultados (14-12-2026):

Filtros (los mismos de la diaria):
  sorpresa  no compra si la última sorpresa de resultados de los 63 días hábiles anteriores es menor que -5 %
  bajadas   no compra si en 21 sesiones (unos 30 días) ha tenido más bajadas que subidas de recomendación
Reglas de cartera (las de reglas_cartera.py, con cartera sombra; la sombra es la estrategia con sus filtros):
  freno     si la sombra cae más de un 20 % desde su máximo, no compra hasta que supera su media de 50 sesiones
  corr      no compra una acción con correlación (60 sesiones) mayor que 0,7 con alguna posición
Control desplazado: el mismo filtro con la señal de 252 sesiones antes (misma proporción de exclusiones, sin
información). Si el control mejora tanto como el filtro, la mejora del filtro es casualidad.

Configuraciones
  puntuación (COMBINAR=puntuacion): base, sorpresa, sorpresa+freno, sorpresa+corr, sorpresa+freno+corr,
      sorpresa+bajadas, sorpresa+bajadas+freno, control sorpresa desplazada
  momentum (COMBINAR=momentum): base, bajadas, bajadas+sorpresa, bajadas+freno, bajadas+corr,
      bajadas+sorpresa+freno, bajadas+sorpresa+corr, control bajadas desplazadas
20 inicios (2016-01-01 más 0, 3, ..., 57 sesiones) hasta hoy; periodos 2016-21, 2022-25 y 2026.

Decisión: nota = rentabilidad anual 2016-21 + 0,3 x caída máxima 2016-21 (medias de los 20 inicios).
Se queda la combinación de mejor nota si cumple todo:
  1. nota mayor que la del filtro solo (sorpresa en puntuación, bajadas en momentum) en más de 1 punto;
  2. rentabilidad 2022-25 no más de 3 puntos por debajo del filtro solo;
  3. caída máxima 2016-26 menor (en valor absoluto) que la del filtro solo;
  4. el filtro solo mejora la nota de base en al menos 1 punto más que su control desplazado.
Si pasa, se añade a la simulación diaria como estrategia nueva (no sustituye a ninguna).

Uso: COMBINAR=puntuacion python experimentos/combinar.py carpeta_salida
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
import reglas_cartera  # noqa: E402
from bolsa.estrategias import Momentum  # noqa: E402
from puntuacion_busqueda import BASE, PuntB, anual, caida, indicadores_extra  # noqa: E402
from puntuacion_yahoo import preparar_senales  # noqa: E402

CONFIGS = {
    "puntuacion": ["base", "sorpresa", "sorpresa+freno", "sorpresa+corr", "sorpresa+freno+corr",
                   "sorpresa+bajadas", "sorpresa+bajadas+freno", "control_sorpresa"],
    "momentum": ["base", "bajadas", "bajadas+sorpresa", "bajadas+freno", "bajadas+corr",
                 "bajadas+sorpresa+freno", "bajadas+sorpresa+corr", "control_bajadas"],
}
REGLAS = {"freno": "freno_dd20", "corr": "correlacion"}
PERIODOS = [("2016-21", None, "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"), ("2026", "2025-12-31", None)]
DESPLAZ = 252


def partes(conf):
    if conf.startswith("control_"):
        return [conf[8:]], [], True
    p = [] if conf == "base" else conf.split("+")
    return [x for x in p if x not in REGLAS], [REGLAS[x] for x in p if x in REGLAS], False


def estrategia_filtrada(univ, base, filtros, sen, desplazada):
    e = PuntB(univ, dict(BASE)) if base == "puntuacion" else Momentum(univ, "m", ("amplio",))
    if not filtros:
        return e
    orig = e.candidatos
    fechas = sen["sor"].index

    def candidatos(est, d, m, tickers):
        res = orig(est, d, m, tickers)
        i = fechas.get_loc(d) - (DESPLAZ if desplazada else 0)
        if i < 0:
            return res
        sor = sen["sor"].iloc[i]
        n30 = sen["neto30"].iloc[i]
        fil = []
        for c in res:
            if "sorpresa" in filtros:
                sv = sor.get(c[0], np.nan)
                if sv == sv and sv < -0.05:
                    continue
            if "bajadas" in filtros and n30.get(c[0], 0) < 0:
                continue
            fil.append(c)
        return fil
    e.candidatos = candidatos
    return e


def main(sal):
    t0 = time.time()
    base = os.environ.get("COMBINAR", "puntuacion")
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    sen = preparar_senales(m)
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    actual = {}

    # reglas_cartera.crear crea la estrategia (y su sombra) con _nueva: se le dan los filtros de la configuración
    reglas_cartera._nueva = lambda u, b: estrategia_filtrada(u, base, actual["f"], sen, actual["desp"])

    filas, curvas = [], {}
    for k in range(20):
        for conf in CONFIGS[base]:
            filtros, reglas, desp = partes(conf)
            actual.update(f=filtros, desp=desp)
            s = reglas_cartera.ejecutar_una(univ, m, base, reglas, fechas[3 * k], None)
            curvas[f"{conf}|{k}"] = s
            f = dict(config=conf, inicio=k, r_total=anual(s), dd_total=caida(s))
            for et, a, b in PERIODOS:
                x = s[(s.index >= (a or "1900")) & (s.index <= (b or "2100"))]
                f[f"r_{et}"] = anual(x) if et != "2026" else 100 * (x.iloc[-1] / x.iloc[0] - 1)
                f[f"dd_{et}"] = caida(x)
            f["nota_2016_21"] = f["r_2016-21"] + 0.3 * f["dd_2016-21"]
            for y in range(2017, 2027):
                x, prev = s[s.index.year <= y], s[s.index.year < y]
                f[str(y)] = 100 * (x.iloc[-1] / prev.iloc[-1] - 1)
            filas.append(f)
        print(f"inicio {k} hecho ({(time.time() - t0) / 60:.0f} min)", flush=True)
        pd.DataFrame(filas).to_csv(os.path.join(sal, "por_inicio.csv"), index=False)
    pd.DataFrame(curvas).to_csv(os.path.join(sal, "curvas.csv.gz"))
    df = pd.DataFrame(filas)
    res = df.drop(columns="inicio").groupby("config").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "resumen.csv"))
    print(res.T.to_string())

    # decisión con las reglas de la cabecera
    med = df.drop(columns="inicio").groupby("config").mean()
    solo = "sorpresa" if base == "puntuacion" else "bajadas"
    ctrl = f"control_{solo}"
    print(f"\nDecisión ({base}): filtro solo '{solo}' nota {med.loc[solo, 'nota_2016_21']:.1f}, "
          f"control {med.loc[ctrl, 'nota_2016_21']:.1f}, base {med.loc['base', 'nota_2016_21']:.1f}")
    c4 = (med.loc[solo, "nota_2016_21"] - med.loc["base", "nota_2016_21"]) >= \
         (med.loc[ctrl, "nota_2016_21"] - med.loc["base", "nota_2016_21"]) + 1
    print(f"  4. filtro mejor que su control en 1 punto o más: {c4}")
    combos = [c for c in CONFIGS[base] if c not in ("base", solo, ctrl)]
    mejor = max(combos, key=lambda c: med.loc[c, "nota_2016_21"])
    c1 = med.loc[mejor, "nota_2016_21"] > med.loc[solo, "nota_2016_21"] + 1
    c2 = med.loc[mejor, "r_2022-25"] >= med.loc[solo, "r_2022-25"] - 3
    c3 = med.loc[mejor, "dd_total"] > med.loc[solo, "dd_total"]
    print(f"  mejor combinación {mejor}: nota {med.loc[mejor, 'nota_2016_21']:.1f}; 1. {c1}; 2. {c2}; 3. {c3}")
    print(f"  resultado: {'PASA' if c1 and c2 and c3 and c4 else 'no pasa'}")
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
