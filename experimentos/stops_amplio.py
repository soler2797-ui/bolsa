"""Ajuste de los stops en el universo amplio (los de 20 % / 10 % se fijaron con la lista sesgada).

Reglas fijadas antes de ver resultados (14-12-2026):

Estrategias: puntuación con filtro de sorpresa (puntuacion_sorpresa_amplio) y momentum con filtro de bajadas
(momentum_analistas_amplio), las candidatas de la diaria. Mismos filtros que experimentos/combinar.py.

Stop: fase 1 a una distancia d1 por debajo del máximo desde la compra; cuando ese stop llega al precio de compra,
fase 2 a una distancia d2 del máximo. El stop nunca baja (motor sin cambios).
  Fijos: d1 en {15, 20, 25, 30, 40 %} x d2 en {7, 10, 15, 20 %}, sin d2 > d1 (19 variantes). Actual: 20 / 10.
  Por volatilidad (volatilidad mensual = desviación diaria de 252 sesiones x raíz de 21):
    vol_k2       d1 = 2 x vol, entre 10 % y 40 %; d2 = 10 %
    vol_k2.5     d1 = 2,5 x vol; d2 = 10 %
    vol_k3       d1 = 3 x vol; d2 = 10 %
    vol_k2.5_f1  d1 = 2,5 x vol; d2 = 1 x vol, entre 5 % y 25 %
    vol_k2.5_f1.5 d1 = 2,5 x vol; d2 = 1,5 x vol, entre 5 % y 25 %
Protocolo: cribado 2016-2021 con 5 inicios (nota = rentabilidad + 0,3 x caída máxima). Comprobación 2016-2026 con
20 inicios de la actual (20/10) y las 3 mejores del cribado.
Decisión para cada estrategia: la mejor en la comprobación (nota 2016-21, 20 inicios) se cambia si cumple todo:
  1. nota mayor que la actual en más de 1 punto;
  2. rentabilidad 2022-25 como mucho 3 puntos por debajo de la actual;
  3. al menos 2 vecinas en el cribado también superan a la actual (fijos: d1 o d2 un paso más o menos;
     volatilidad: k1 medio punto más o menos, o la misma k1 con otra fase 2), para no quedarse con un pico de ruido.
Si pasa, se añade a la diaria como estrategia nueva con esos stops.

Uso: python experimentos/stops_amplio.py carpeta_salida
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

D1 = [0.15, 0.20, 0.25, 0.30, 0.40]
D2 = [0.07, 0.10, 0.15, 0.20]
FIJOS = [f"fijo_{int(a * 100)}_{int(b * 100)}" for a in D1 for b in D2 if b <= a]
VOL = ["vol_k2", "vol_k2.5", "vol_k3", "vol_k2.5_f1", "vol_k2.5_f1.5"]
ACTUAL = "fijo_20_10"
BASES = {"puntuacion": ["sorpresa"], "momentum": ["bajadas"]}
PERIODOS = [("2016-21", None, "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"), ("2026", "2025-12-31", None)]


def vecinas(v):
    if v.startswith("fijo_"):
        a, b = (int(x) / 100 for x in v.split("_")[1:])
        i, j = D1.index(a), D2.index(b)
        cand = [(i + di, j) for di in (-1, 1)] + [(i, j + dj) for dj in (-1, 1)]
        return [f"fijo_{int(D1[x] * 100)}_{int(D2[y] * 100)}" for x, y in cand
                if 0 <= x < len(D1) and 0 <= y < len(D2) and D2[y] <= D1[x]]
    return {"vol_k2": ["vol_k2.5"], "vol_k2.5": ["vol_k2", "vol_k3", "vol_k2.5_f1", "vol_k2.5_f1.5"],
            "vol_k3": ["vol_k2.5"], "vol_k2.5_f1": ["vol_k2.5", "vol_k2.5_f1.5"],
            "vol_k2.5_f1.5": ["vol_k2.5", "vol_k2.5_f1"]}[v]


def crear(univ, base, var, sen, volm):
    e = estrategia_filtrada(univ, base, BASES[base], sen, False)
    if var.startswith("fijo_"):
        a, b = (int(x) / 100 for x in var.split("_")[1:])
        return e, a, b
    partes = var.split("_")
    k1 = float(partes[1][1:])
    orig = e.al_cierre

    def al_cierre(est, d, m):
        ords = orig(est, d, m) or []
        v = volm.loc[d]
        for o in ords:
            if o.get("accion") == "comprar":
                x = v.get(o["ticker"], np.nan)
                if x == x:
                    o["stop_inicial"] = float(np.clip(k1 * x, 0.10, 0.40))
        return ords
    e.al_cierre = al_cierre
    if len(partes) == 3:
        k2 = float(partes[2][1:])
        e.distancias_fase2 = lambda est, d, m: {t: float(np.clip(k2 * volm.at[d, t], 0.05, 0.25))
                                                for t in est["posiciones"] if volm.at[d, t] == volm.at[d, t]}
    return e, 0.20, 0.10


def ejecutar_una(univ, m, base, var, sen, volm, inicio, fin):
    e, a, b = crear(univ, base, var, sen, volm)
    config.STOP_INICIAL, config.STOP_FASE2 = a, b
    est = nuevo_estado(var)
    for d in m.fechas[(m.fechas >= inicio) & (m.fechas <= (fin or "2100-01-01"))]:
        procesar_dia(est, e, d, m)
    return pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})


def main(sal):
    t0 = time.time()
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    sen = preparar_senales(m)
    volm = m.ind("volat252") * np.sqrt(21)
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    inicios5 = [fechas[i] for i in (0, 12, 24, 36, 48)]

    crib = []
    for base in BASES:
        for var in FIJOS + VOL:
            rs, dds = [], []
            for ini in inicios5:
                s = ejecutar_una(univ, m, base, var, sen, volm, ini, "2021-12-31")
                rs.append(anual(s))
                dds.append(caida(s))
            crib.append(dict(base=base, var=var, r=np.mean(rs), dd=np.mean(dds), nota=np.mean(rs) + 0.3 * np.mean(dds)))
            print(f"  {base} {var}: {crib[-1]['r']:.1f} %/año, caída {crib[-1]['dd']:.1f}, nota {crib[-1]['nota']:.1f} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)
            pd.DataFrame(crib).to_csv(os.path.join(sal, "cribado.csv"), index=False)
    crib = pd.DataFrame(crib)

    elegidas = {}
    for base in BASES:
        c = crib[crib.base == base].set_index("var")
        top = [v for v in c.nota.sort_values(ascending=False).index if v != ACTUAL][:3]
        elegidas[base] = [ACTUAL] + top
        print(f"{base}: a comprobar {elegidas[base]}", flush=True)

    filas, curvas = [], {}
    for k in range(20):
        for base, vars_ in elegidas.items():
            for var in vars_:
                s = ejecutar_una(univ, m, base, var, sen, volm, fechas[3 * k], None)
                curvas[f"{base}:{var}|{k}"] = s
                f = dict(base=base, var=var, inicio=k, r_total=anual(s), dd_total=caida(s))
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
        pd.DataFrame(filas).to_csv(os.path.join(sal, "comprobacion_por_inicio.csv"), index=False)
    pd.DataFrame(curvas).to_csv(os.path.join(sal, "curvas.csv.gz"))
    df = pd.DataFrame(filas)
    res = df.drop(columns="inicio").groupby(["base", "var"]).agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "comprobacion_resumen.csv"))
    print(res.T.to_string())

    med = df.drop(columns="inicio").groupby(["base", "var"]).mean()
    for base in BASES:
        mb = med.loc[base]
        mejor = max((v for v in mb.index if v != ACTUAL), key=lambda v: mb.loc[v, "nota_2016_21"])
        c1 = mb.loc[mejor, "nota_2016_21"] > mb.loc[ACTUAL, "nota_2016_21"] + 1
        c2 = mb.loc[mejor, "r_2022-25"] >= mb.loc[ACTUAL, "r_2022-25"] - 3
        cb = crib[crib.base == base].set_index("var").nota
        nv = sum(cb.get(v, -1e9) > cb[ACTUAL] for v in vecinas(mejor))
        c3 = nv >= 2
        print(f"\nDecisión {base}: mejor {mejor} nota {mb.loc[mejor, 'nota_2016_21']:.1f} frente a "
              f"{mb.loc[ACTUAL, 'nota_2016_21']:.1f}; 1. {c1}; 2. {c2}; 3. {c3} ({nv} vecinas mejores); "
              f"resultado: {'PASA' if c1 and c2 and c3 else 'no pasa'}")
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
