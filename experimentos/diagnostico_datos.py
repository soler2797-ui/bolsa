"""Diagnóstico: la misma estrategia (puntuación con y sin filtro de sorpresa) da 2-3 puntos al año distintos según la
ejecución. Guarda una huella por acción de los precios descargados y las operaciones del inicio 0, para comparar
dos ejecuciones lanzadas a la vez (diagnostico_a y diagnostico_b).

Uso: python experimentos/diagnostico_datos.py carpeta_salida
"""
import hashlib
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
from puntuacion_busqueda import anual, indicadores_extra  # noqa: E402
from puntuacion_yahoo import preparar_senales  # noqa: E402


def main(sal):
    t0 = time.time()
    os.makedirs(sal, exist_ok=True)
    config.ESTRATEGIAS_ACTIVAS = ["puntuacion_fija_amplio"]
    univ, _, m = ejecutar.preparar(False, None, 13, desde="2016-01-01")
    indicadores_extra(m)
    filas = []
    for t in m.close.columns:
        c = m.close[t]
        v = c.dropna()
        r = np.log(v).diff().dropna()
        filas.append(dict(ticker=t, n=len(v), primera=str(v.index[0].date()) if len(v) else "",
                          ultima=str(v.index[-1].date()) if len(v) else "",
                          suma_log=round(float(r.sum()), 6) if len(r) else np.nan,
                          max_salto=round(float(r.abs().max()), 6) if len(r) else np.nan,
                          huella=hashlib.md5(np.round(v.values, 4).tobytes()).hexdigest()[:10]))
    pd.DataFrame(filas).to_csv(os.path.join(sal, "huellas.csv"), index=False)
    print(f"{len(filas)} columnas; {sum(f['n'] > 0 for f in filas)} con datos; fechas {len(m.fechas)}", flush=True)
    sen = preparar_senales(m)
    fechas = m.fechas[m.fechas >= "2016-01-01"]
    for nombre, filtros in (("base", []), ("sorpresa", ["sorpresa"])):
        e = estrategia_filtrada(univ, "puntuacion", filtros, sen, False)
        est = nuevo_estado(nombre)
        for d in fechas:
            procesar_dia(est, e, d, m)
        s = pd.Series({pd.Timestamp(f): v for f, v in est["historial"]})
        pd.DataFrame(est["operaciones"]).to_csv(os.path.join(sal, f"operaciones_{nombre}.csv"), index=False)
        print(f"{nombre}: {anual(s):.2f} %/año, {len(est['operaciones'])} operaciones", flush=True)
    print(f"Total {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1])
