"""puntuacion_fija con el universo amplio: variantes para reducir sus caídas. 2016 hasta hoy, 20 fechas de inicio.

Parámetros fijados antes de ver resultados:
  base            puntuacion_fija_amplio tal cual (momentum 12-1 y volatilidad de 1 año: a más volatilidad, más puntos)
  vol_neutra      solo el ranking de momentum, con el mismo mínimo de 0,5 (la volatilidad no suma ni resta)
  vol_inversa     momentum y volatilidad al revés (a menos volatilidad, más puntos)
  semaforo        semáforo de momentum_semaforo sobre el ranking de puntuación (top 20)
  reserva         lo mismo, y una roja que entraría deja su hueco en efectivo
  sector_stops    si en las últimas 20 sesiones la estrategia ha tenido 2 o más stops de fase 1 con pérdidas en un
                  sector, las acciones de ese sector pierden 0,25 puntos durante 40 sesiones
  sector_caida    las acciones de un sector cuya mediana está más de un 15 % por debajo de su máximo de 60 sesiones
                  pierden 0,25 puntos
  tope_sector     como mucho 3 posiciones del mismo sector
Sectores: columna sector_amplio de universos/amplio.csv (11 sectores tipo GICS); "Otros" no cuenta como sector.

Uso: python experimentos/puntuacion_caidas.py carpeta_salida
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import ejecutar  # noqa: E402
from bolsa.estrategias import MomentumSemaforo, Puntuacion  # noqa: E402
from bolsa.motor import nuevo_estado, procesar_dia, tickers_ocupados  # noqa: E402

PERIODOS = [("2016-21", "2016-01-01", "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"),
            ("2026", "2025-12-31", "2100-01-01")]


class PuntVar(Puntuacion):
    def __init__(self, univ, nombre, modo="base"):
        super().__init__(univ, tamano_variable=False, amplio=True)
        self.nombre, self.modo = nombre, modo
        self._dd = None

    def puntuaciones(self, est, d, m):
        cfg = config.PUNTUACION
        todos = [t for t in self.validos(d) if t in m.close.columns]
        mom = m.ind("mom12_1").loc[d, todos].rank(pct=True)
        vol = m.ind("volat252").loc[d, todos].rank(pct=True)
        if self.modo == "vol_neutra":
            p = mom
        elif self.modo == "vol_inversa":
            p = (mom + (1 - vol)) / 2
        else:
            p = (mom + vol) / 2
        sec = self.universos["sector_amplio"]
        if self.modo == "sector_stops":
            castigo = penalizados_por_stops(est, d, m, sec)
            p = p - 0.25 * p.index.map(lambda t: sec.get(t) in castigo).astype(float)
        if self.modo == "sector_caida":
            castigo = sectores_en_caida(self, d, m, todos, sec)
            p = p - 0.25 * p.index.map(lambda t: sec.get(t) in castigo).astype(float)
        return p

    def candidatos(self, est, d, m, tickers):
        cfg = config.PUNTUACION
        p = self.puntuaciones(est, d, m).reindex(tickers).dropna()
        p = p[p > cfg["minimo"]].sort_values(ascending=False)
        res = [(t, f"puntuación {v:.2f}", 1.0) for t, v in p.items()]
        if self.modo == "tope_sector":
            sec = self.universos["sector_amplio"]
            cuenta = {}
            for t in tickers_ocupados(est):
                s = sec.get(t, "Otros")
                cuenta[s] = cuenta.get(s, 0) + 1
            filtrados = []
            for c in res:
                s = sec.get(c[0], "Otros")
                if s != "Otros" and cuenta.get(s, 0) >= 3:
                    continue
                cuenta[s] = cuenta.get(s, 0) + 1
                filtrados.append(c)
            res = filtrados
        return res


def penalizados_por_stops(est, d, m, sec):
    i = m.fechas.get_loc(d)
    desde20, desde40 = m.fechas[max(0, i - 20)], m.fechas[max(0, i - 40)]
    pen = est["extra"].setdefault("castigo_sector", {})
    cuenta = {}
    for o in reversed(est["operaciones"]):
        f = pd.Timestamp(o["fecha"])
        if f < desde20:
            break
        if o["tipo"] == "venta" and o["motivo"] == "stop fase 1" and (o.get("resultado") or 0) < 0:
            s = sec.get(o["ticker"], "Otros")
            if s != "Otros":
                cuenta[s] = cuenta.get(s, 0) + 1
    for s, n in cuenta.items():
        if n >= 2:
            pen[s] = str(d.date())
    return {s for s, f in pen.items() if pd.Timestamp(f) >= desde40}


def sectores_en_caida(est_obj, d, m, todos, sec):
    if est_obj._dd is None:
        c = m.close_ffill
        est_obj._dd = c / c.rolling(60, min_periods=20).max() - 1
    dd = est_obj._dd.loc[d, todos]
    g = pd.Series({t: sec.get(t, "Otros") for t in todos})
    med = dd.groupby(g).median()
    return {s for s, v in med.items() if s != "Otros" and v < -0.15}


class PuntSemaforo(MomentumSemaforo):
    """Semáforo de momentum_semaforo aplicado al ranking de puntuación."""

    def __init__(self, univ, nombre, reservar):
        super().__init__(univ, nombre=nombre, universo=("amplio",), reservar=reservar)
        self.punt = PuntVar(univ, "aux")

    def _ranking(self, d, m):
        if self._rank_dia[0] != d:
            p = self.punt.puntuaciones(None, d, m)
            p = p[p > config.PUNTUACION["minimo"]].sort_values(ascending=False)
            self._rank_dia = (d, {t: i + 1 for i, t in enumerate(p.index)})
        return self._rank_dia[1]

    def candidatos(self, est, d, m, tickers):
        sem = est["extra"].get("semaforo", {})
        reservar = self.cfg.get("reservar", False)
        if reservar:
            ocupados = tickers_ocupados(est)
            tickers = list(tickers) + [t for t, s in sem.items()
                                       if s["estado"] == "rojo" and t not in ocupados and t not in tickers]
        res = []
        for t, motivo, f in self.punt.candidatos(est, d, m, tickers):
            s = sem.get(t)
            if s is None:
                res.append((t, motivo))
            elif s["estado"] == "amarillo":
                res.append((t, f"{motivo} (amarilla {s['tipo']})"))
            elif reservar:
                res.append((t, f"{motivo} (roja, hueco reservado)", 0.0))
        return res


def variantes(univ):
    return [PuntVar(univ, "base"), PuntVar(univ, "vol_neutra", "vol_neutra"),
            PuntVar(univ, "vol_inversa", "vol_inversa"), PuntSemaforo(univ, "semaforo", False),
            PuntSemaforo(univ, "reserva", True), PuntVar(univ, "sector_stops", "sector_stops"),
            PuntVar(univ, "sector_caida", "sector_caida"), PuntVar(univ, "tope_sector", "tope_sector")]


def main(sal):
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    curvas = {}
    for k in range(20):
        inicio = fechas[3 * k]
        for e in variantes(univ):
            est = nuevo_estado(e.nombre)
            for d in fechas[fechas >= inicio]:
                procesar_dia(est, e, d, m)
            s = pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})
            curvas[(e.nombre, k)] = s
            pd.DataFrame(est["operaciones"]).assign(inicio=k).to_csv(
                os.path.join(sal, f"operaciones_{e.nombre}.csv"), mode="a", index=False, header=(k == 0))
            print(f"inicio {k} {inicio.date()} {e.nombre}: {s.iloc[-1]:,.0f} €", flush=True)
        pd.DataFrame({f"{n}|{j}": s for (n, j), s in curvas.items()}).to_csv(os.path.join(sal, "curvas.csv.gz"))
    filas = []
    for (n, k), s in curvas.items():
        f = dict(estrategia=n, inicio=k)
        anios = (s.index[-1] - s.index[0]).days / 365.25
        f["r_total"] = 100 * ((s.iloc[-1] / s.iloc[0]) ** (1 / anios) - 1)
        f["dd_total"] = 100 * (s / s.cummax() - 1).min()
        for et, a, b in PERIODOS:
            x = s[s.index <= b] if a == "2016-01-01" else s[(s.index >= a) & (s.index <= b)]
            an = (x.index[-1] - x.index[0]).days / 365.25
            f[f"r_{et}"] = 100 * ((x.iloc[-1] / x.iloc[0]) ** (1 / an) - 1) if et != "2026" else 100 * (x.iloc[-1] / x.iloc[0] - 1)
            f[f"dd_{et}"] = 100 * (x / x.cummax() - 1).min()
        for y in range(2016, 2027):
            x, prev = s[s.index.year <= y], s[s.index.year < y]
            if len(prev):
                f[str(y)] = 100 * (x.iloc[-1] / prev.iloc[-1] - 1)
        filas.append(f)
    r = pd.DataFrame(filas)
    r.to_csv(os.path.join(sal, "por_inicio.csv"), index=False)
    res = r.drop(columns="inicio").groupby("estrategia").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "resumen.csv"))
    print(res.T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
