"""Búsqueda de mejoras de puntuacion_fija con el universo amplio (pertenencia histórica).

Reglas fijadas antes de ver resultados:
- Fase A (cribado): cada cambio por separado sobre la base, solo con 2016-2021 y 5 fechas de inicio
  (2016-01-01 más 0, 12, 24, 36 y 48 sesiones).
- Nota de calibración = rentabilidad anual 2016-21 + 0,3 x caída máxima 2016-21 (la caída es negativa):
  10 puntos menos de caída valen lo mismo que 3 puntos de rentabilidad al año.
- Fase B (combinación): partiendo de la base, se añaden los cambios de la fase A de mejor a peor nota,
  uno por familia, y se queda cada uno solo si sube la nota de calibración.
- Fase C (comprobación): base, la mejor combinación y los 5 mejores cambios sueltos, con 20 fechas de inicio
  y de 2016 a hoy. 2022-2026 no se ha usado para elegir nada.

Uso: python experimentos/puntuacion_busqueda.py carpeta_salida
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import ejecutar  # noqa: E402
from bolsa.estrategias import MomentumSemaforo, Puntuacion  # noqa: E402
from bolsa.motor import nuevo_estado, procesar_dia, tickers_ocupados  # noqa: E402

BASE = dict(w_vol=1.0, mom="12_1", vol_max=None, liq=0, tope_sector=None, tope_pais=None, n_pos=10, stop=0.20,
            sector_pen=None, semaforo=None, minimo=0.5)
CAMBIOS = [  # (familia, cambios)
    ("w_vol", dict(w_vol=0.5)), ("w_vol", dict(w_vol=0.0)), ("w_vol", dict(w_vol=-0.5)), ("w_vol", dict(w_vol=-1.0)),
    ("mom", dict(mom="mix")), ("mom", dict(mom="6_1")),
    ("vol_max", dict(vol_max=0.9)), ("vol_max", dict(vol_max=0.7)),
    ("liq", dict(liq=2e6)), ("liq", dict(liq=1e7)), ("liq", dict(liq=3e7)),
    ("tope_sector", dict(tope_sector=2)), ("tope_sector", dict(tope_sector=3)),
    ("tope_pais", dict(tope_pais=3)), ("tope_pais", dict(tope_pais=5)),
    ("n_pos", dict(n_pos=15)), ("n_pos", dict(n_pos=20)),
    ("stop", dict(stop=0.15)), ("stop", dict(stop=0.25)),
    ("sector_pen", dict(sector_pen="stops")), ("sector_pen", dict(sector_pen="caida")),
    ("semaforo", dict(semaforo="semaforo")), ("semaforo", dict(semaforo="reserva")),
    ("minimo", dict(minimo=0.6)), ("minimo", dict(minimo=0.7)),
]
PERIODOS = [("2016-21", None, "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"), ("2026", "2025-12-31", None)]


def nombre(p):
    dif = [f"{k}={v}" for k, v in p.items() if BASE.get(k) != v]
    return "base" if not dif else ",".join(dif)


# ---------------------------------------------------------------------------
def indicadores_extra(m):
    if "mom6_1" not in m._ind:
        m._ind["mom6_1"] = m._por_ticker(m.close, lambda s: s.shift(21) / s.shift(126) - 1)
        m._ind["mom3_1"] = m._por_ticker(m.close, lambda s: s.shift(21) / s.shift(63) - 1)
        c = m.close_ffill
        m._ind["dd60"] = c / c.rolling(60, min_periods=20).max() - 1


class PuntB(Puntuacion):
    frecuencia = "W"

    def __init__(self, univ, p):
        super().__init__(univ, tamano_variable=False, amplio=True)
        self.p = p
        self.nombre = nombre(p)

    def puntuaciones(self, est, d, m):
        p = self.p
        todos = [t for t in self.validos(d) if t in m.close.columns]
        if p["liq"]:
            imp = m.ind("importe50").loc[d, todos]
            todos = [t for t in todos if imp.get(t, 0) >= p["liq"]]
        if p["mom"] == "12_1":
            mom = m.ind("mom12_1").loc[d, todos].rank(pct=True)
        elif p["mom"] == "6_1":
            mom = m.ind("mom6_1").loc[d, todos].rank(pct=True)
        else:
            mom = sum(m.ind(n).loc[d, todos].rank(pct=True) for n in ("mom12_1", "mom6_1", "mom3_1")) / 3
        vol = m.ind("volat252").loc[d, todos].rank(pct=True)
        w = p["w_vol"]
        punt = (mom + w * vol) / (1 + w) if w >= 0 else (mom + (-w) * (1 - vol)) / (1 - w)
        punt = punt[mom.notna() & vol.notna()]
        if p["vol_max"]:
            punt = punt[vol.reindex(punt.index) <= p["vol_max"]]
        sec = self.universos["sector_amplio"]
        if p["sector_pen"] == "stops" and est is not None:
            castigo = sectores_con_stops(est, d, m, sec)
            punt = punt - 0.25 * punt.index.map(lambda t: sec.get(t) in castigo).astype(float)
        elif p["sector_pen"] == "caida":
            dd = m.ind("dd60").loc[d, punt.index]
            g = pd.Series({t: sec.get(t, "Otros") for t in punt.index})
            med = dd.groupby(g).median()
            castigo = {s for s, v in med.items() if s != "Otros" and v < -0.15}
            punt = punt - 0.25 * punt.index.map(lambda t: sec.get(t) in castigo).astype(float)
        return punt

    def candidatos(self, est, d, m, tickers):
        p = self.p
        punt = self.puntuaciones(est, d, m).reindex(tickers).dropna()
        punt = punt[punt > p["minimo"]].sort_values(ascending=False)
        res = [(t, f"puntuación {v:.2f}", 1.0) for t, v in punt.items()]
        if p["tope_sector"] or p["tope_pais"]:
            sec, cs, cp = self.universos["sector_amplio"], {}, {}
            pais = lambda t: t.rsplit(".", 1)[1] if "." in t else "US"  # noqa: E731
            for t in tickers_ocupados(est):
                cs[sec.get(t, "Otros")] = cs.get(sec.get(t, "Otros"), 0) + 1
                cp[pais(t)] = cp.get(pais(t), 0) + 1
            fil = []
            for c in res:
                s, pa = sec.get(c[0], "Otros"), pais(c[0])
                if p["tope_sector"] and s != "Otros" and cs.get(s, 0) >= p["tope_sector"]:
                    continue
                if p["tope_pais"] and cp.get(pa, 0) >= p["tope_pais"]:
                    continue
                cs[s], cp[pa] = cs.get(s, 0) + 1, cp.get(pa, 0) + 1
                fil.append(c)
            res = fil
        return res


def sectores_con_stops(est, d, m, sec):
    i = m.fechas.get_loc(d)
    desde20, desde40 = m.fechas[max(0, i - 20)], m.fechas[max(0, i - 40)]
    pen = est["extra"].setdefault("castigo_sector", {})
    cuenta = {}
    for o in reversed(est["operaciones"]):
        if pd.Timestamp(o["fecha"]) < desde20:
            break
        if o["tipo"] == "venta" and o["motivo"] == "stop fase 1" and (o.get("resultado") or 0) < 0:
            s = sec.get(o["ticker"], "Otros")
            if s != "Otros":
                cuenta[s] = cuenta.get(s, 0) + 1
    for s, n in cuenta.items():
        if n >= 2:
            pen[s] = str(d.date())
    return {s for s, f in pen.items() if pd.Timestamp(f) >= desde40}


class PuntSem(MomentumSemaforo):
    """Semáforo de momentum_semaforo sobre el ranking de una PuntB."""

    def __init__(self, univ, p):
        super().__init__(univ, nombre=nombre(p), universo=("amplio",), reservar=(p["semaforo"] == "reserva"))
        self.punt = PuntB(univ, dict(p, semaforo=None))
        self.p = p

    def _ranking(self, d, m):
        if self._rank_dia[0] != d:
            s = self.punt.puntuaciones(None, d, m)
            s = s[s > self.p["minimo"]].sort_values(ascending=False)
            self._rank_dia = (d, {t: i + 1 for i, t in enumerate(s.index)})
        return self._rank_dia[1]

    def candidatos(self, est, d, m, tickers):
        sem = est["extra"].get("semaforo", {})
        reservar = self.cfg.get("reservar", False)
        if reservar:
            ocup = tickers_ocupados(est)
            tickers = list(tickers) + [t for t, s in sem.items()
                                       if s["estado"] == "rojo" and t not in ocup and t not in tickers]
        res = []
        for t, motivo, f in self.punt.candidatos(est, d, m, tickers):
            s = sem.get(t)
            if s is None:
                res.append((t, motivo))
            elif s["estado"] == "amarillo":
                res.append((t, motivo))
            elif reservar:
                res.append((t, motivo + " (roja, hueco reservado)", 0.0))
        return res


def crear(univ, p):
    return PuntSem(univ, p) if p["semaforo"] else PuntB(univ, p)


# ---------------------------------------------------------------------------
def ejecutar_una(univ, m, p, inicio, fin):
    config.MAX_POSICIONES, config.STOP_INICIAL = p["n_pos"], p["stop"]
    e = crear(univ, p)
    est = nuevo_estado(e.nombre)
    fechas = m.fechas[(m.fechas >= inicio) & (m.fechas <= (fin or "2100-01-01"))]
    for d in fechas:
        procesar_dia(est, e, d, m)
    config.MAX_POSICIONES, config.STOP_INICIAL = 10, 0.20
    return pd.Series({pd.Timestamp(f): v for f, v in est["historial"]}), est


def anual(x):
    an = (x.index[-1] - x.index[0]).days / 365.25
    return 100 * ((x.iloc[-1] / x.iloc[0]) ** (1 / an) - 1)


def caida(x):
    return 100 * (x / x.cummax() - 1).min()


def nota_calibracion(univ, m, p, inicios, cache):
    k = nombre(p)
    if k in cache:
        return cache[k]
    rs, dds = [], []
    for ini in inicios:
        s, _ = ejecutar_una(univ, m, p, ini, "2021-12-31")
        rs.append(anual(s))
        dds.append(caida(s))
    r, dd = float(np.mean(rs)), float(np.mean(dds))
    cache[k] = dict(config=k, r_cal=r, dd_cal=dd, nota=r + 0.3 * dd, r_sd=float(np.std(rs)))
    print(f"  {k}: {r:.1f} %/año, caída {dd:.1f}, nota {r + 0.3 * dd:.1f}", flush=True)
    return cache[k]


def main(sal):
    t0 = time.time()
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    print("sectores:", pd.Series(univ["sector_amplio"]).value_counts().to_dict(), flush=True)
    indicadores_extra(m)
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    inicios5 = [fechas[i] for i in (0, 12, 24, 36, 48)]
    cache = {}

    print("Fase A", flush=True)
    base = nota_calibracion(univ, m, BASE, inicios5, cache)
    filas = []
    for fam, cambio in CAMBIOS:
        r = nota_calibracion(univ, m, dict(BASE, **cambio), inicios5, cache)
        filas.append(dict(familia=fam, cambio=json.dumps(cambio), **r, mejora=r["nota"] - base["nota"]))
    fa = pd.DataFrame(filas).sort_values("mejora", ascending=False)
    fa.to_csv(os.path.join(sal, "fase_a.csv"), index=False)
    print(fa[["config", "r_cal", "dd_cal", "nota", "mejora"]].round(1).to_string(), flush=True)

    print("Fase B", flush=True)
    actual, nota_act, usadas, pasos = dict(BASE), base["nota"], set(), []
    for _, f in fa[fa.mejora > 0].iterrows():
        if f.familia in usadas:
            continue
        prueba = dict(actual, **json.loads(f.cambio))
        r = nota_calibracion(univ, m, prueba, inicios5, cache)
        queda = r["nota"] > nota_act
        pasos.append(dict(paso=f.config, nota=r["nota"], queda=queda))
        if queda:
            actual, nota_act = prueba, r["nota"]
            usadas.add(f.familia)
    pd.DataFrame(pasos).to_csv(os.path.join(sal, "fase_b.csv"), index=False)
    print("Mejor combinación:", nombre(actual), round(nota_act, 1), flush=True)

    print("Fase C", flush=True)
    finales = [BASE, actual] + [dict(BASE, **json.loads(c)) for c in fa.cambio.head(5)]
    vistos, configs = set(), []
    for p in finales:
        if nombre(p) not in vistos:
            vistos.add(nombre(p))
            configs.append(p)
    curvas, filas = {}, []
    for k in range(20):
        for p in configs:
            s, est = ejecutar_una(univ, m, p, fechas[3 * k], None)
            curvas[f"{nombre(p)}|{k}"] = s
            f = dict(config=nombre(p), inicio=k, r_total=anual(s), dd_total=caida(s))
            for et, a, b in PERIODOS:
                x = s[(s.index >= (a or "1900")) & (s.index <= (b or "2100"))]
                f[f"r_{et}"] = anual(x) if et != "2026" else 100 * (x.iloc[-1] / x.iloc[0] - 1)
                f[f"dd_{et}"] = caida(x)
            for y in range(2017, 2027):
                x, prev = s[s.index.year <= y], s[s.index.year < y]
                f[str(y)] = 100 * (x.iloc[-1] / prev.iloc[-1] - 1)
            filas.append(f)
        print(f"  inicio {k} hecho ({(time.time() - t0) / 60:.0f} min)", flush=True)
        pd.DataFrame(filas).to_csv(os.path.join(sal, "fase_c_por_inicio.csv"), index=False)
    pd.DataFrame(curvas).to_csv(os.path.join(sal, "fase_c_curvas.csv.gz"))
    res = pd.DataFrame(filas).drop(columns="inicio").groupby("config").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "fase_c_resumen.csv"))
    print(res.T.to_string())
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
