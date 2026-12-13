"""puntuacion_fija_amplio con datos de Yahoo que tienen histórico: sorpresa de resultados y cambios de recomendación.

Reglas fijadas antes de ver resultados:
- Sorpresa = (beneficio real - estimado) / |estimado| que da Yahoo, utilizable desde la sesión siguiente a la fecha
  de resultados. Cuenta la última de los 63 días hábiles anteriores (unos 3 meses).
- Cambios de recomendación (solo EE. UU. y Canadá): subidas menos bajadas de los últimos 30 días naturales.
- Variantes:
    base                    puntuacion_fija_amplio
    sorpresa_ranking        tercera señal: ranking de la sorpresa (sin dato = 0,5)
    sin_sorpresa_negativa   no compra si la última sorpresa es negativa
    sin_sorpresa_muy_neg    no compra si la última sorpresa es menor que -5 %
    sin_bajadas             no compra si en 30 días hay más bajadas que subidas de recomendación
    cambios_ranking         tercera señal: ranking de subidas menos bajadas en 90 días (sin dato = 0,5)
    sin_neg_y_sin_bajadas   las dos exclusiones
- Se elige con 2016-2021 (nota = rentabilidad + 0,3 x caída máxima) y se mira 2022-2026 aparte.
20 fechas de inicio, de 2016 a hoy.

Uso: python experimentos/puntuacion_yahoo.py carpeta_salida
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
from bolsa.estrategias import Momentum  # noqa: E402
from bolsa.motor import nuevo_estado, procesar_dia  # noqa: E402
from puntuacion_busqueda import BASE, PuntB, anual, caida, indicadores_extra  # noqa: E402

HIST = "docs/experimentos/descargar_externos_hist"
VARIANTES = ["base", "sorpresa_ranking", "sin_sorpresa_negativa", "sin_sorpresa_muy_neg", "sin_bajadas",
             "cambios_ranking", "sin_neg_y_sin_bajadas",
             "mom:base", "mom:sin_sorpresa_negativa", "mom:sin_bajadas", "mom:sin_neg_y_sin_bajadas"]
PERIODOS = [("2016-21", None, "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"), ("2026", "2025-12-31", None)]


def preparar_senales(m):
    fechas = m.fechas
    r = pd.read_csv(os.path.join(HIST, "resultados.csv.gz"))
    r["fecha"] = pd.to_datetime(r.fecha, utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    r = r.dropna(subset=["fecha", "eps_estimado", "eps_real"])
    r = r[r.eps_estimado.abs() > 1e-9]
    r["sorpresa"] = (r.eps_real - r.eps_estimado) / r.eps_estimado.abs()
    pos = np.searchsorted(fechas.values, r.fecha.values, side="right")  # primera sesión posterior
    r = r[pos < len(fechas)]
    r["efectiva"] = fechas[pos[pos < len(fechas)]]
    r = r.sort_values("efectiva").drop_duplicates(["ticker", "efectiva"], keep="last")
    sor = r.pivot(index="efectiva", columns="ticker", values="sorpresa").reindex(fechas).ffill(limit=63)
    c = pd.read_csv(os.path.join(HIST, "cambios_analistas.csv.gz"))
    fcol = [x for x in c.columns if "date" in x.lower()][0]
    acol = [x for x in c.columns if x.lower() == "action"][0]
    c["fecha"] = pd.to_datetime(c[fcol], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    c["v"] = c[acol].map({"up": 1, "down": -1}).fillna(0)
    c = c[c.v != 0].dropna(subset=["fecha"])
    pos = np.searchsorted(fechas.values, c.fecha.values, side="right")
    c = c[pos < len(fechas)]
    c["efectiva"] = fechas[pos[pos < len(fechas)]]
    diario = c.groupby(["efectiva", "ticker"]).v.sum().unstack().reindex(fechas).fillna(0)
    neto30 = diario.rolling(21, min_periods=1).sum()
    neto90 = diario.rolling(63, min_periods=1).sum()
    bajadas30 = diario.clip(upper=0).rolling(21, min_periods=1).sum()
    print(f"sorpresas: {sor.notna().any().sum()} tickers; cambios: {diario.shape[1]} tickers", flush=True)
    return dict(sor=sor, neto30=neto30, neto90=neto90, bajadas30=bajadas30, con_cambios=set(diario.columns))


class PuntY(PuntB):
    def __init__(self, univ, modo, sen):
        super().__init__(univ, dict(BASE))
        self.nombre, self.modo, self.sen = modo, modo, sen

    def puntuaciones(self, est, d, m):
        p = super().puntuaciones(est, d, m)
        if self.modo == "sorpresa_ranking":
            s = self.sen["sor"].loc[d].reindex(p.index).rank(pct=True).fillna(0.5)
            p = (2 * p + s) / 3
        elif self.modo == "cambios_ranking":
            s = self.sen["neto90"].loc[d].reindex(p.index)
            s = s[s.index.isin(self.sen["con_cambios"])].rank(pct=True).reindex(p.index).fillna(0.5)
            p = (2 * p + s) / 3
        return p

    def candidatos(self, est, d, m, tickers):
        res = super().candidatos(est, d, m, tickers)
        sor = self.sen["sor"].loc[d] if d in self.sen["sor"].index else pd.Series(dtype=float)
        n30 = self.sen["neto30"].loc[d] if d in self.sen["neto30"].index else pd.Series(dtype=float)
        fil = []
        for c in res:
            t = c[0]
            sv = sor.get(t, np.nan)
            if self.modo in ("sin_sorpresa_negativa", "sin_neg_y_sin_bajadas") and sv == sv and sv < 0:
                continue
            if self.modo == "sin_sorpresa_muy_neg" and sv == sv and sv < -0.05:
                continue
            if self.modo in ("sin_bajadas", "sin_neg_y_sin_bajadas") and n30.get(t, 0) < 0:
                continue
            fil.append(c)
        return fil


def filtrar(modo, sen, d, res):
    sor = sen["sor"].loc[d] if d in sen["sor"].index else pd.Series(dtype=float)
    n30 = sen["neto30"].loc[d] if d in sen["neto30"].index else pd.Series(dtype=float)
    fil = []
    for c in res:
        sv = sor.get(c[0], np.nan)
        if modo in ("sin_sorpresa_negativa", "sin_neg_y_sin_bajadas") and sv == sv and sv < 0:
            continue
        if modo in ("sin_bajadas", "sin_neg_y_sin_bajadas") and n30.get(c[0], 0) < 0:
            continue
        fil.append(c)
    return fil


def crear(univ, modo, sen):
    if not modo.startswith("mom:"):
        return PuntY(univ, modo, sen)
    e = Momentum(univ, modo, ("amplio",))
    orig = e.candidatos
    sub = modo[4:]
    e.candidatos = lambda est, d, m, t: filtrar(sub, sen, d, orig(est, d, m, t))
    return e


def main(sal):
    t0 = time.time()
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    sen = preparar_senales(m)
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    filas, curvas = [], {}
    for k in range(20):
        for modo in VARIANTES:
            e = crear(univ, modo, sen)
            est = nuevo_estado(modo)
            for d in fechas[fechas >= fechas[3 * k]]:
                procesar_dia(est, e, d, m)
            s = pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})
            curvas[f"{modo}|{k}"] = s
            f = dict(config=modo, inicio=k, r_total=anual(s), dd_total=caida(s))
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
    res = pd.DataFrame(filas).drop(columns="inicio").groupby("config").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "resumen.csv"))
    print(res.T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
