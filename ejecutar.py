"""Simulador de estrategias de bolsa con dinero ficticio.

Uso:
  python ejecutar.py diario                         -> procesa los días nuevos y actualiza el informe
  python ejecutar.py backtest --desde 2016-01-01    -> prueba las estrategias con datos históricos
  python ejecutar.py optimizar --desde 2015-01-01 --corte 2021-12-31  -> prueba combinaciones de parámetros
  python ejecutar.py universo                       -> vuelve a buscar la lista de acciones pequeñas
"""
import argparse
import datetime as dt
import json
import os
import sys

import pandas as pd

import config
from bolsa import analisis, control, datos, informe, universos
from bolsa.estrategias import crear_estrategias
from bolsa.motor import ajustar_splits, nuevo_estado, procesar_dia

RAIZ = os.path.dirname(os.path.abspath(__file__))


def _guardar(estados, ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(estados, f, ensure_ascii=False, indent=1, default=float)
    os.replace(tmp, ruta)


def preparar(con_pequenas=True, mercado=None, anios=None, desde=None, extra=()):
    """extra: valores que hay que descargar aunque ya no estén en ninguna lista (posiciones abiertas)."""
    univ = universos.cargar(refrescar_pequenas=con_pequenas, desde=desde)
    if not con_pequenas:
        univ["pequenas"], univ["pequenas_primera"] = [], {}
    estrategias = crear_estrategias(univ)
    if not con_pequenas:
        estrategias = [e for e in estrategias if not e.nombre.startswith(("pequenas_azar", "momentum_pequenas"))]
    tickers = sorted({t for e in estrategias for t in e.tickers_necesarios()} | set(extra))
    m = mercado or datos.cargar_mercado(tickers, anios or config.ANIOS_HISTORIA)
    return univ, estrategias, m


def diario(mercado=None, carpeta_estado=None, ahora=None, rehacer_desde=None):
    """rehacer_desde: vuelve a simular todas las estrategias desde esa fecha (primer día solo deciden), con
    10.000 € y sin el estado anterior."""
    carpeta_estado = carpeta_estado or os.path.join(RAIZ, "estado")
    ruta = os.path.join(carpeta_estado, "estado.json")
    estados = json.load(open(ruta, encoding="utf-8")) if os.path.exists(ruta) else {}
    if rehacer_desde:
        estados = {}
    en_cartera = {t for e in estados.values() for t in e["posiciones"]} | \
                 {o["ticker"] for e in estados.values() for o in e["pendientes"]}
    univ, estrategias, m = preparar(True, mercado, extra=en_cartera)
    fechas = m.fechas
    ahora = ahora or dt.datetime.now(dt.timezone.utc)
    # solo días con EE. UU. cerrado: fuera las fechas posteriores a hoy (UTC), que existen porque Australia y Japón
    # abren a las 23:00-00:00 UTC, y hoy si aún no son las 22:00 UTC
    while len(fechas) and (fechas[-1].date() > ahora.date() or
                           (fechas[-1].date() == ahora.date() and ahora.hour < 22)):
        fechas = fechas[:-1]
    fechas, pendientes = control.quitar_incompletos(m, fechas)
    # con el último día completo: en la barra de mañana solo hay Asia y las candidatas saldrían todas asiáticas
    from bolsa import externos
    externos.actualizar(carpeta_estado, estados, estrategias, m, univ, d=fechas[-1])
    for e in estrategias:
        est = estados.get(e.nombre) or nuevo_estado(e.nombre)
        if rehacer_desde:
            nuevas = fechas[fechas >= pd.Timestamp(rehacer_desde)]
        elif est["ultima_fecha"] is None:
            nuevas = fechas[-1:]  # el primer día solo se decide; se compra en la apertura siguiente
        else:
            nuevas = fechas[fechas > pd.Timestamp(est["ultima_fecha"])]
        ajustar_splits(est, m)
        for d in nuevas:
            procesar_dia(est, e, d, m)
        ajustar_splits(est, m, solo_marcar=True)
        estados[e.nombre] = est
        if len(nuevas):
            print(f"{e.nombre}: {len(nuevas)} día(s) procesados hasta {est['ultima_fecha']}")
    _guardar(estados, ruta)
    desc = {e.nombre: e.descripcion for e in estrategias}
    extra = analisis.html_stops(analisis.analizar_stops(estados, m))
    extra = control.html_avisos(control.revisar(estados, m, fechas, carpeta_estado, pendientes)) + \
        externos.html_senales(carpeta_estado, estados, univ.get("sector_amplio", {}), univ["nombres"]) + extra
    if config.KRONOS["activo"]:
        from bolsa import kronos_ia
        kronos_ia.comprobar(m)
        ruta_k = os.path.join(carpeta_estado, "kronos_previsiones.csv")
        try:
            kronos_ia.registrar(m, estados, ruta_k, hasta=fechas[-1])
            seguimiento = kronos_ia.html_seguimiento(kronos_ia.evaluar(m, ruta_k))
        except Exception as e:
            print(f"  aviso: fallo en el seguimiento de Kronos: {e}")
            seguimiento = ""
        extra = f"<p>Kronos: {kronos_ia.estado()}.</p>" + extra + seguimiento
    informe.generar(estados, desc, univ["nombres"], os.path.join(RAIZ, "docs", "index.html"),
                    "Simulación en tiempo real", extra)
    informe.exportar_csv(estados, carpeta_estado)
    return estados


def backtest(desde, hasta=None, con_pequenas=False, mercado=None, carpeta=None, solo=None):
    """solo: lista de estrategias que se prueban (por defecto, todas las del backtest)."""
    carpeta = carpeta or os.path.join(RAIZ, "resultados_backtest")
    if solo:  # solo se descargan los precios de esas estrategias
        config.ESTRATEGIAS_ACTIVAS = list(solo)
    atras = config.REBOTE["anios_atras"] + 1 if "rebote" in config.ESTRATEGIAS_ACTIVAS else 2
    anios = (dt.date.today() - pd.Timestamp(desde).date()).days / 365.25 + atras
    univ, estrategias, m = preparar(con_pequenas, mercado, anios, desde=desde)
    estrategias = [e for e in estrategias if not getattr(e, "solo_diario", False)
                   and e.nombre not in config.EXCLUIR_BACKTEST]
    if con_pequenas:
        print("Aviso: la lista de acciones pequeñas es la de hoy; el backtest con ella está sesgado.")
    fechas = m.fechas[(m.fechas >= pd.Timestamp(desde)) & (m.fechas <= pd.Timestamp(hasta or "2100-01-01"))]
    estados = {}
    for e in estrategias:
        est = nuevo_estado(e.nombre)
        for d in fechas:
            procesar_dia(est, e, d, m)
        estados[e.nombre] = est
        print(f"{e.nombre}: {est['historial'][-1][1]:,.0f} €" if est["historial"] else e.nombre)
    _guardar(estados, os.path.join(carpeta, "estado.json"))
    desc = {e.nombre: e.descripcion for e in estrategias}
    stops = analisis.analizar_stops(estados, m)
    stops.to_csv(os.path.join(carpeta, "stops.csv"), index=False)
    informe.generar(estados, desc, univ["nombres"], os.path.join(carpeta, "informe.html"),
                    f"Backtest desde {desde}",
                    '<p><a href="anteriores/">Ver backtests anteriores</a></p>' + analisis.html_stops(stops))
    informe.exportar_csv(estados, carpeta)
    return estados


def optimizar(desde, corte, hasta=None, carpeta=None, mercado=None):
    carpeta = carpeta or os.path.join(RAIZ, "resultados_optimizacion")
    anios = (dt.date.today() - pd.Timestamp(desde).date()).days / 365.25 + config.REBOTE["anios_atras"] + 1
    univ, estrategias, m = preparar(False, mercado, anios, desde=desde)
    estrategias = [e for e in estrategias if not getattr(e, "solo_diario", False)]
    fechas = m.fechas[(m.fechas >= pd.Timestamp(desde)) & (m.fechas <= pd.Timestamp(hasta or "2100-01-01"))]
    return analisis.optimizar(estrategias, fechas, m, corte, carpeta)


def senales(desde, hasta, carpeta=None, mercado=None):
    from bolsa import senales as sn
    carpeta = carpeta or os.path.join(RAIZ, "resultados_senales")
    anios = (dt.date.today() - pd.Timestamp(desde).date()).days / 365.25 + 6
    univ = universos.cargar(refrescar_pequenas=False)
    m = mercado or datos.cargar_mercado(univ["grandes"], anios)
    tickers = [t for t in univ["grandes"] if t in m.close.columns and m.close[t].notna().sum() > 300]
    return sn.analizar(m, tickers, desde, hasta, carpeta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["diario", "backtest", "optimizar", "senales", "universo"])
    ap.add_argument("--corte", default="2021-12-31", help="fin del periodo 1 en la optimización")
    ap.add_argument("--desde", default="2016-01-01")
    ap.add_argument("--hasta", default=None)
    ap.add_argument("--con-pequenas", action="store_true")
    ap.add_argument("--carpeta", default=None, help="carpeta de resultados del backtest")
    ap.add_argument("--solo", default=None, help="estrategias del backtest separadas por comas (por defecto, todas)")
    ap.add_argument("--rehacer-desde", default=None, help="diario: vuelve a simular todo desde esa fecha")
    a = ap.parse_args()
    os.chdir(RAIZ)
    sys.path.insert(0, RAIZ)
    if a.modo == "diario":
        diario(rehacer_desde=a.rehacer_desde)
    elif a.modo == "backtest":
        backtest(a.desde, a.hasta, a.con_pequenas, carpeta=a.carpeta, solo=a.solo.split(",") if a.solo else None)
    elif a.modo == "senales":
        senales(a.desde, a.hasta or "2021-12-31", a.carpeta)
    elif a.modo == "optimizar":
        optimizar(a.desde, a.corte, a.hasta, a.carpeta)
    else:
        universos.buscar_pequenas()
