"""Listas de acciones: grandes (archivo fijo, editable) y pequeñas (buscador de Yahoo Finance)."""
import datetime as dt
import os

import pandas as pd

import config

RAIZ = os.path.dirname(os.path.dirname(__file__))
F_GRANDES = os.path.join(RAIZ, "universos", "grandes.csv")
F_PEQUENAS = os.path.join(RAIZ, "universos", "pequenas.csv")
F_PEQUENAS_FECHA = os.path.join(RAIZ, "universos", "pequenas_fecha.txt")  # día de la última búsqueda
F_PEQUENAS_ANTES = os.path.join(RAIZ, "universos", "pequenas_anteriores.csv")  # las que salieron de la lista
F_AMPLIO = os.path.join(RAIZ, "universos", "amplio.csv")
MONEDAS_VALIDAS = {"EUR", "USD", "GBp", "GBP", "CAD", "CHF", "SEK", "DKK", "NOK", "JPY", "HKD", "AUD", "KRW", "INR",
                   "PLN", "TWD"}
F_PERTENENCIA = os.path.join(RAIZ, "universos", "pertenencia.csv")


class Pertenencia:
    """Fechas en las que cada acción estaba en alguno de los índices del universo amplio.

    pertenencia.csv tiene una fila por tramo: ticker, indice, desde, hasta (vacío = sigue dentro).
    Una acción sin ningún tramo que cubra la fecha no se puede comprar ese día.
    """

    def __init__(self, ruta):
        self.tramos = {}
        if not os.path.exists(ruta):
            return
        p = pd.read_csv(ruta, dtype=str).fillna("")
        for t, de, ha in zip(p.ticker, p.desde, p.hasta):
            self.tramos.setdefault(t, []).append((pd.Timestamp(de), pd.Timestamp(ha) if ha else pd.Timestamp.max))
        self._dia = (None, None)

    def miembros(self, d):
        """Conjunto de tickers que estaban dentro el día d (se guarda el último día pedido)."""
        if self._dia[0] != d:
            self._dia = (d, {t for t, ts in self.tramos.items() if any(a <= d <= b for a, b in ts)})
        return self._dia[1]


def sin_repetidas(df):
    """Deja una sola cotización por empresa, la de su bolsa principal, y quita las plataformas secundarias
    (.IL, .XC, .AQ), donde casi no hay negociación y los precios de Yahoo son incoherentes."""
    import re
    suf = df.ticker.map(lambda t: t.rsplit(".", 1)[1] if "." in t else "US")
    df = df[~suf.isin({"IL", "XC", "AQ"})].copy()
    quitar = {"inc", "incorporated", "corp", "corporation", "ltd", "limited", "plc", "co", "company", "sa", "ag", "se",
              "nv", "ab", "asa", "oyj", "spa", "uab", "holding", "holdings", "group", "grp", "the", "ord", "or", "shs", "sh", "usd"}

    def clave(n):
        n = re.sub(r"(?<=\w)\.(?=\w\b)", "", str(n).lower())  # n.v. -> nv
        ws = [w for w in re.findall(r"[a-z0-9]+", n) if w not in quitar and len(w) > 1]
        return " ".join(ws[:3])

    def orden(t):
        s = t.rsplit(".", 1)[1] if "." in t else "US"
        if s == "US":
            return 3 if len(t) == 5 and t[-1] in "FY" else 0  # cinco letras acabadas en F o Y: OTC de una extranjera
        return {"F": 5, "MU": 5, "SG": 5, "HM": 5, "BE": 5, "DU": 5, "NE": 4, "DE": 2}.get(s, 1)

    df["_c"] = df.nombre.map(clave)
    df["_o"] = df.ticker.map(orden)
    df = df.sort_values("_o", kind="stable")
    df = df[(df._c == "") | ~df._c.duplicated()]
    return df.sort_index().drop(columns=["_c", "_o"])


def buscar_pequenas():
    """Usa el buscador de acciones de Yahoo para hacer la lista de empresas pequeñas."""
    import yfinance as yf
    from yfinance import EquityQuery as Q
    cfg = config.PEQUENAS
    hoy = dt.datetime.now()
    filas = []
    for region in cfg["regiones"]:
        q = Q("and", [Q("eq", ["region", region]),
                      Q("btwn", ["intradaymarketcap", cfg["capitalizacion_min"], cfg["capitalizacion_max"]])])
        obtenidas = 0
        for offset in range(0, cfg["max_por_region"] * 3, 250):
            try:
                r = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
            except Exception as e:
                print(f"  aviso: buscador falla en {region}: {e}")
                break
            quotes = r.get("quotes", []) if isinstance(r, dict) else []
            if not quotes:
                break
            for c in quotes:
                ms = c.get("firstTradeDateMilliseconds")
                if not ms:
                    continue
                f0 = dt.datetime.utcfromtimestamp(ms / 1000)
                anios = (hoy - f0).days / 365.25
                if cfg["anios_cotizando_min"] <= anios <= cfg["anios_cotizando_max"] + 1:
                    filas.append(dict(ticker=c["symbol"], nombre=c.get("shortName") or c.get("longName", ""),
                                      region=region, moneda=c.get("currency", ""),
                                      primera_cotizacion=f0.date().isoformat(),
                                      capitalizacion=c.get("marketCap")))
                    obtenidas += 1
            if obtenidas >= cfg["max_por_region"]:
                break
    df = pd.DataFrame(filas).drop_duplicates("ticker") if filas else pd.DataFrame()
    if len(df):
        df = sin_repetidas(df.reset_index(drop=True))
    vieja = pd.read_csv(F_PEQUENAS) if os.path.exists(F_PEQUENAS) else pd.DataFrame()
    if len(df) and len(df) >= 0.5 * len(vieja):  # con menos de la mitad, el buscador ha fallado a medias
        # las que salen se guardan aparte: puede haber posiciones abiertas y hace falta su moneda y su nombre
        if len(vieja):
            antes = pd.read_csv(F_PEQUENAS_ANTES) if os.path.exists(F_PEQUENAS_ANTES) else pd.DataFrame()
            antes = pd.concat([antes, vieja]).drop_duplicates("ticker", keep="last")
            antes[~antes.ticker.isin(df.ticker)].to_csv(F_PEQUENAS_ANTES, index=False)
        df.to_csv(F_PEQUENAS, index=False)
        with open(F_PEQUENAS_FECHA, "w") as f:
            f.write(hoy.date().isoformat())
        print(f"Lista de acciones pequeñas actualizada: {len(df)} valores")
    else:
        print("No se ha podido actualizar la lista de acciones pequeñas; se mantiene la anterior")


def cargar(refrescar_pequenas=True, desde=None):
    """Listas de acciones. desde=None (simulación diaria): del universo amplio solo las que están hoy en su índice.
    Con fecha (backtest): todas las que han estado en algún índice desde esa fecha."""
    g = pd.read_csv(F_GRANDES)
    universos = dict(grandes=list(g.ticker), sectores=dict(zip(g.ticker, g.sector)),
                     nombres=dict(zip(g.ticker, g.nombre)))
    universos["pertenencia"] = per = Pertenencia(F_PERTENENCIA)
    if os.path.exists(F_AMPLIO):
        from .datos import MONEDAS_CONOCIDAS
        a = pd.read_csv(F_AMPLIO, dtype=str).fillna("")
        universos["amplio_hoy"] = list(a.ticker[a.actual == "1"])  # lista de hoy, sin pertenencia (control)
        # control: lista de hoy, solo los índices con historia (sin KOSPI 200 ni Stoxx 600 fuera de los nacionales)
        con_historia = {t for t, ind in zip(pd.read_csv(F_PERTENENCIA, dtype=str).ticker,
                                             pd.read_csv(F_PERTENENCIA, dtype=str).indice)
                        if ind not in ("kospi200", "stoxx600", "grandes")} if os.path.exists(F_PERTENENCIA) else set()
        universos["amplio_hoy_hist"] = [t for t in universos["amplio_hoy"] if t in con_historia]
        if desde is None:
            universos["amplio"] = list(a.ticker[a.actual == "1"])
        else:
            d0 = pd.Timestamp(desde)
            universos["amplio"] = [t for t in a.ticker if any(b >= d0 for _, b in per.tramos.get(t, []))]
        universos["sector_amplio"] = dict(zip(a.ticker, a.get("sector_amplio", a.sector)))
        for t, n, se, mo in zip(a.ticker, a.nombre, a.sector, a.moneda):
            universos["nombres"].setdefault(t, n)
            universos["sectores"].setdefault(t, se)
            if mo in MONEDAS_VALIDAS:
                MONEDAS_CONOCIDAS[t] = mo
    else:
        universos["amplio"] = universos["amplio_hoy"] = universos["amplio_hoy_hist"] = []
    if refrescar_pequenas:
        # la fecha va en un archivo: en GitHub Actions el archivo de la lista siempre parece recién creado
        ultima = open(F_PEQUENAS_FECHA).read().strip() if os.path.exists(F_PEQUENAS_FECHA) else "2000-01-01"
        viejo = (not os.path.exists(F_PEQUENAS) or
                 (dt.date.today() - dt.date.fromisoformat(ultima)).days > config.PEQUENAS["dias_refresco"])
        if viejo:
            try:
                buscar_pequenas()
            except Exception as e:
                print(f"  aviso: no se pudo usar el buscador de Yahoo: {e}")
    if os.path.exists(F_PEQUENAS):
        p = pd.read_csv(F_PEQUENAS)
        universos["pequenas"] = list(p.ticker)
        universos["pequenas_primera"] = dict(zip(p.ticker, p.primera_cotizacion))
        from .datos import MONEDAS_CONOCIDAS
        if os.path.exists(F_PEQUENAS_ANTES):
            a = pd.read_csv(F_PEQUENAS_ANTES)
            MONEDAS_CONOCIDAS.update({t: mo for t, mo in zip(a.ticker, a.moneda.fillna("")) if mo in MONEDAS_VALIDAS})
            universos["nombres"].update(dict(zip(a.ticker, a.nombre.fillna(""))))
        MONEDAS_CONOCIDAS.update({t: mo for t, mo in zip(p.ticker, p.moneda.fillna("")) if mo in MONEDAS_VALIDAS})
        universos["nombres"].update(dict(zip(p.ticker, p.nombre.fillna(""))))
    else:
        universos["pequenas"] = []
        universos["pequenas_primera"] = {}
    return universos
