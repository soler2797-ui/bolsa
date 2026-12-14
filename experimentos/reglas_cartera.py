"""Reglas de cartera para reducir las caídas de puntuacion_fija_amplio y momentum_amplio.

Reglas fijadas antes de ver resultados (todas sobre la estrategia base, sin cambiar cómo elige):
  curva_ma100        no compra cuando el valor de la cartera está por debajo de su media de 100 sesiones
  curva_ma100_vende  además vende todo el día que cruza por debajo; vuelve a comprar cuando cruza por encima
  freno_dd20         si la cartera cae más de un 20 % desde su máximo, no compra hasta que supera su media de 50
  vol_objetivo       tamaño de cada compra = normal x 20 % / volatilidad de la cartera en 60 sesiones (entre 0,5 y 1,5)
  correlacion        no compra una acción cuya correlación (60 sesiones) con alguna posición pase de 0,7
  salida_ranking     el primer día de cada semana vende las posiciones que han bajado de la mitad del ranking
  pais_tendencia     solo compra si la mediana de su país (cierre / media de 200) está por encima de 1
  sector_tendencia   lo mismo con su sector amplio
Protocolo: cribado con 2016-2021 y 5 inicios; nota = rentabilidad + 0,3 x caída máxima; combinación de las que
mejoran (una a una, se queda si sube la nota); comprobación 2016-2026 con 20 inicios de base, mejor combinación
y las 4 mejores reglas sueltas. Se hace para las dos estrategias.

Uso: python experimentos/reglas_cartera.py carpeta_salida
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import ejecutar  # noqa: E402
from bolsa.estrategias import Momentum, primer_dia  # noqa: E402
from bolsa.motor import nuevo_estado, procesar_dia, tickers_ocupados  # noqa: E402
from puntuacion_busqueda import BASE, PuntB, anual, caida, indicadores_extra  # noqa: E402

REGLAS = os.environ.get("REGLAS", "curva_ma100,curva_ma100_vende,freno_dd20,vol_objetivo,correlacion,"
                        "salida_ranking,pais_tendencia,sector_tendencia").split(",")
EXCLUYENTES = [{"curva_ma100", "curva_ma100_vende", "freno_dd20"}]
PERIODOS = [("2016-21", None, "2021-12-31"), ("2022-25", "2021-12-31", "2025-12-31"), ("2026", "2025-12-31", None)]


def pais(t):
    return t.rsplit(".", 1)[1] if "." in t else "US"


def _nueva(univ, base):
    return PuntB(univ, dict(BASE)) if base == "puntuacion" else Momentum(univ, "m", ("amplio",))


def crear(univ, base, reglas):
    e = _nueva(univ, base)
    # Las reglas de curva miran una cartera "sombra" que sigue la estrategia base sin reglas: si mirasen la propia
    # cartera, al quedarse en efectivo la curva se aplana y no vuelve a cruzar nunca su media.
    sombra = dict(e=_nueva(univ, base), est=nuevo_estado("sombra"), ultimo=None)
    e.nombre = f"{base}:{'+'.join(sorted(reglas)) or 'base'}"
    orig_cand, orig_cierre = e.candidatos, e.al_cierre
    sec = univ["sector_amplio"]

    def ranking(d, m):
        if base == "puntuacion":
            return e.puntuaciones(None, d, m).rank(pct=True)
        v = [t for t in e.validos(d) if t in m.close.columns]
        return m.ind("mom12_1").loc[d, v].rank(pct=True)

    def curva(est):
        h = est["historial"]
        return pd.Series([v for _, v in h]) if h else pd.Series(dtype=float)

    def curva_sombra(d, m):
        if sombra["ultimo"] != d:
            procesar_dia(sombra["est"], sombra["e"], d, m)
            sombra["ultimo"] = d
        return curva(sombra["est"])

    def candidatos(est, d, m, tickers):
        res = orig_cand(est, d, m, tickers)
        if "pais_tendencia" in reglas or "sector_tendencia" in reglas:
            v = [t for t in e.validos(d) if t in m.close.columns]
            r = (m.close.loc[d, v] / m.ind("sma200").loc[d, v]).dropna()
            if "pais_tendencia" in reglas:
                ok = r.groupby(r.index.map(pais)).median()
                res = [c for c in res if ok.get(pais(c[0]), 0) > 1]
            if "sector_tendencia" in reglas:
                ok = r.groupby(r.index.map(lambda t: sec.get(t, "Otros"))).median()
                res = [c for c in res if ok.get(sec.get(c[0], "Otros"), 0) > 1]
        if "correlacion" in reglas and est["posiciones"]:
            i = m.fechas.get_loc(d)
            ventana = m.close.iloc[max(0, i - 60):i + 1]
            rets = np.log(ventana).diff()
            pos = [t for t in est["posiciones"] if t in rets.columns]
            fil = []
            for c in res[:40]:
                if c[0] in rets.columns and pos:
                    cc = rets[pos].corrwith(rets[c[0]]).max()
                    if cc == cc and cc > 0.7:
                        continue
                fil.append(c)
                if len(fil) >= config.MAX_POSICIONES:
                    break
            res = fil
        if "vol_objetivo" in reglas:
            s = curva(est)
            if len(s) > 61:
                vol = np.log(s.iloc[-61:]).diff().std() * np.sqrt(252)
                f = float(np.clip(0.20 / vol, 0.5, 1.5)) if vol > 0 else 1.0
                res = [(c[0], c[1], (c[2] if len(c) > 2 else 1.0) * f) for c in res]
        return res

    def al_cierre(est, d, m):
        usa_sombra = any(r in reglas for r in ("curva_ma100", "curva_ma100_vende", "freno_dd20"))
        s = curva_sombra(d, m) if usa_sombra else curva(est)
        ordenes = []
        if "salida_ranking" in reglas and primer_dia(m, d, "W") and est["posiciones"]:
            rk = ranking(d, m)
            for t in list(est["posiciones"]):
                if rk.get(t, 1.0) < 0.5 and not any(o["ticker"] == t for o in est["pendientes"]):
                    ordenes.append(dict(accion="vender", ticker=t, motivo="baja del ranking"))
        defensa = False
        if len(s) > 100 and ("curva_ma100" in reglas or "curva_ma100_vende" in reglas):
            ma = s.iloc[-100:].mean()
            defensa = s.iloc[-1] < ma
            if "curva_ma100_vende" in reglas and defensa:
                prev_ma = s.iloc[-101:-1].mean()
                if s.iloc[-2] >= prev_ma:  # cruce hacia abajo: vender todo
                    ordenes += [dict(accion="vender", ticker=t, motivo="cartera bajo su media de 100")
                                for t in est["posiciones"] if not any(o["ticker"] == t for o in ordenes)]
        if "freno_dd20" in reglas and len(s) > 50:
            fr = est["extra"].get("freno", False)
            if s.iloc[-1] < 0.8 * s.max():  # (curva de la sombra)
                fr = True
            elif fr and s.iloc[-1] > s.iloc[-50:].mean():
                fr = False
            est["extra"]["freno"] = fr
            defensa = defensa or fr
        if defensa:
            return ordenes
        vendidas = {o["ticker"] for o in ordenes}
        nuevas = orig_cierre(est, d, m) or []
        return ordenes + [o for o in nuevas if o["ticker"] not in vendidas]

    e.candidatos, e.al_cierre = candidatos, al_cierre
    return e


def ejecutar_una(univ, m, base, reglas, inicio, fin):
    e = crear(univ, base, reglas)
    est = nuevo_estado(e.nombre)
    for d in m.fechas[(m.fechas >= inicio) & (m.fechas <= (fin or "2100-01-01"))]:
        procesar_dia(est, e, d, m)
    return pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})


def main(sal):
    t0 = time.time()
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    inicios5 = [fechas[i] for i in (0, 12, 24, 36, 48)]
    cache, todas_c = {}, []

    def nota(base, reglas):
        k = (base, tuple(sorted(reglas)))
        if k not in cache:
            rs, dds = [], []
            for ini in inicios5:
                s = ejecutar_una(univ, m, base, reglas, ini, "2021-12-31")
                rs.append(anual(s))
                dds.append(caida(s))
            cache[k] = dict(base=base, reglas="+".join(sorted(reglas)) or "base", r_cal=np.mean(rs),
                            dd_cal=np.mean(dds), nota=np.mean(rs) + 0.3 * np.mean(dds))
            print(f"  {cache[k]['base']} {cache[k]['reglas']}: {cache[k]['r_cal']:.1f} %/año, "
                  f"caída {cache[k]['dd_cal']:.1f}, nota {cache[k]['nota']:.1f}", flush=True)
            pd.DataFrame(cache.values()).to_csv(os.path.join(sal, "cribado.csv"), index=False)
        return cache[k]

    finales = {}
    for base in ["puntuacion", "momentum"]:
        n0 = nota(base, [])["nota"]
        sueltas = sorted(((nota(base, [r])["nota"] - n0, r) for r in REGLAS), reverse=True)
        actual, nact = [], n0
        for mej, r in sueltas:
            if mej <= 0:
                break
            if any(r in g and any(x in g for x in actual) for g in EXCLUYENTES):
                continue
            n = nota(base, actual + [r])["nota"]
            if n > nact:
                actual, nact = actual + [r], n
        print(f"{base}: mejor combinación {actual} (nota {nact:.1f} frente a {n0:.1f})", flush=True)
        confs = [[], actual] + [[r] for _, r in sueltas[:4]]
        vistos = []
        for c in confs:
            if sorted(c) not in vistos:
                vistos.append(sorted(c))
        finales[base] = vistos

    filas, curvas = [], {}
    for k in range(20):
        for base, confs in finales.items():
            for reglas in confs:
                s = ejecutar_una(univ, m, base, reglas, fechas[3 * k], None)
                nom = f"{base}:{'+'.join(reglas) or 'base'}"
                curvas[f"{nom}|{k}"] = s
                f = dict(config=nom, inicio=k, r_total=anual(s), dd_total=caida(s))
                for et, a, b in PERIODOS:
                    x = s[(s.index >= (a or "1900")) & (s.index <= (b or "2100"))]
                    f[f"r_{et}"] = anual(x) if et != "2026" else 100 * (x.iloc[-1] / x.iloc[0] - 1)
                    f[f"dd_{et}"] = caida(x)
                for y in range(2017, 2027):
                    x, prev = s[s.index.year <= y], s[s.index.year < y]
                    f[str(y)] = 100 * (x.iloc[-1] / prev.iloc[-1] - 1)
                filas.append(f)
        print(f"inicio {k} hecho ({(time.time() - t0) / 60:.0f} min)", flush=True)
        pd.DataFrame(filas).to_csv(os.path.join(sal, "comprobacion_por_inicio.csv"), index=False)
    pd.DataFrame(curvas).to_csv(os.path.join(sal, "comprobacion_curvas.csv.gz"))
    res = pd.DataFrame(filas).drop(columns="inicio").groupby("config").agg(["mean", "std"]).round(1)
    res.to_csv(os.path.join(sal, "comprobacion_resumen.csv"))
    print(res.T.to_string())
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
