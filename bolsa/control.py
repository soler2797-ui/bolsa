"""Control diario: busca datos raros y registros parados, y los pone en el informe y en el registro."""
import html
import os

import pandas as pd

SALTO_MAX = 15        # % que puede moverse una cartera en un día sin avisar
VENTA_MIN, VENTA_MAX = -60, 200   # % de una venta fuera de lo normal
SESIONES_SIN_PRECIO = 5
# días sin datos nuevos a partir de los que un registro externo se da por parado
PARADO = {"noticias.csv": 4, "trump.csv": 4, "cambios_analistas.csv": 7}


AMERICA = {"US", "TO", "V", "NE", "CN"}
ASIA = {"T", "KS", "KQ", "HK", "AX", "NS", "BO", "TW", "SS", "SZ"}


def region(t):
    s = t.rsplit(".", 1)[1] if "." in t else "US"
    return "América" if s in AMERICA else "Asia" if s in ASIA else "Europa"


def quitar_incompletos(m, fechas, max_dias=5):
    """Quita del final los días en los que a Yahoo todavía le faltan los precios de Europa o de América.

    Pasada la medianoche UTC, Yahoo da vacía muchas veces la barra del día que acaba de cerrar y la rellena horas
    después. Si se procesa así, ese día no se miran los stops de esa región ni se ejecutan sus compras, y ya no se
    vuelve a mirar. Un día está pendiente si en una región hay menos de la mitad de precios de lo normal y no hay
    ningún día posterior con precios de esa región (si lo hay, fue festivo). Pasados max_dias se procesa igual.
    Devuelve (fechas, avisos)."""
    c = m.close.loc[m.close.index.isin(fechas[-15:])]
    n = {}
    for r in ("Europa", "América"):
        cols = [t for t in c.columns if region(t) == r]
        if len(cols) >= 5:
            x = c[cols].notna().sum(axis=1)
            n[r] = x >= 0.5 * x.median()
    avisos = []
    while len(fechas):
        d = fechas[-1]
        faltan = [r for r, ok in n.items() if d in ok.index and not ok.loc[d:].any()]
        if not faltan or (m.fechas[-1] - d).days > max_dias:
            break
        avisos.append(f"{d.date()}: Yahoo aún no da los precios de {' ni de '.join(faltan)}; se procesará en la próxima ejecución")
        fechas = fechas[:-1]
    return fechas, avisos


def revisar(estados, m, fechas, carpeta_estado, previos=()):
    """Lista de avisos del último día procesado."""
    avisos = list(previos)
    if not len(fechas):
        return ["No hay ningún día completo en los precios descargados"]
    ultimo = str(fechas[-1].date())
    for n, e in estados.items():
        h = e["historial"]
        if e["ultima_fecha"] != ultimo:
            avisos.append(f"{n}: último día procesado {e['ultima_fecha']}, se esperaba {ultimo}")
        if len(h) > 1 and h[-2][1]:
            r = 100 * (h[-1][1] / h[-2][1] - 1)
            if abs(r) > SALTO_MAX:
                avisos.append(f"{n}: la cartera se mueve un {r:+.1f} % en un día")
        for o in e["operaciones"]:
            r = o.get("rentabilidad_pct")
            if o["fecha"] == ultimo and r is not None and not VENTA_MIN < r < VENTA_MAX:
                avisos.append(f"{n}: venta de {o['ticker']} con {r:+.0f} %, a {o['precio']} €")
        for t in e["posiciones"]:
            v = m.close[t].last_valid_index() if t in m.close.columns else None
            n_sin = int((fechas > v).sum()) if v is not None else None
            if n_sin is None or n_sin >= SESIONES_SIN_PRECIO:
                avisos.append(f"{n}: {t} en cartera sin precio" + (f" desde hace {n_sin} sesiones" if n_sin else ""))
    for f, dias in PARADO.items():
        ruta = os.path.join(carpeta_estado, "externos", f)
        if not os.path.exists(ruta):
            continue
        ult = pd.to_datetime(pd.read_csv(ruta, dtype=str).fecha.str[:10], errors="coerce").max()
        if pd.isna(ult) or (fechas[-1] - ult).days > dias:
            avisos.append(f"{f}: sin datos nuevos desde {'' if pd.isna(ult) else ult.date()}; "
                          "las estrategias que lo usan corren sin ese filtro")
    for a in avisos:
        print(f"  AVISO: {a}")
    return avisos


def html_avisos(avisos):
    if not avisos:
        return "<h2>Control de datos</h2><p>Sin avisos.</p>"
    return "<h2>Control de datos</h2><ul>" + "".join(f"<li>{html.escape(a)}</li>" for a in avisos) + "</ul>"
