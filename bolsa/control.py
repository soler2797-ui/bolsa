"""Control diario: busca datos raros y registros parados, y los pone en el informe y en el registro."""
import html
import os

import pandas as pd

SALTO_MAX = 15        # % que puede moverse una cartera en un día sin avisar
VENTA_MIN, VENTA_MAX = -60, 200   # % de una venta fuera de lo normal
SESIONES_SIN_PRECIO = 5
# días sin datos nuevos a partir de los que un registro externo se da por parado
PARADO = {"noticias.csv": 4, "trump.csv": 4, "cambios_analistas.csv": 7}


def revisar(estados, m, fechas, carpeta_estado):
    """Lista de avisos del último día procesado."""
    avisos = []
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
