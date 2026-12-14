"""Construye el universo amplio y la composición histórica de cada índice.

Salidas:
  universos/amplio.csv       todas las acciones que han estado en algún índice desde 2014 y tienen precios en Yahoo
                             (ticker, nombre, pais, sector, moneda, actual, indices)
  universos/pertenencia.csv  tramos de pertenencia: ticker, indice, desde, hasta (vacío = sigue dentro)
  universos/informe_universo.md  cobertura por índice y año

Fuentes:
  - S&P 500: composición diaria del repositorio fja05680/sp500 (desde 1996).
  - El resto: versiones de Wikipedia al principio de cada trimestre (herramientas/explorar_wiki.py).
    Para Europa se usan los índices nacionales, porque Wikipedia solo tiene la lista del Stoxx 600 desde 2026.

Uso (en GitHub Actions, que llega a Wikipedia, GitHub y Yahoo):
  python herramientas/construir_universo.py --wiki carpeta_wiki --sp500 carpeta_fja
(el workflow "Construir universo amplio" lo hace todo)
"""
import argparse
import collections
import datetime as dt
import gzip
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from wiki_indices import INDICES, extraer  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOY = pd.Timestamp(dt.date.today())

# Índices que entran en la lista actual (simulación diaria)
ACTUALES = ["sp500", "tsx60", "stoxx600", "nikkei225", "hsi", "kospi200", "nifty50", "asx200"]
# Índices que dan la composición histórica fuera de EE. UU.
HISTORICOS = ["tsx60", "nikkei225", "hsi", "kospi200", "nifty50", "asx200", "stoxx600",
              "dax", "cac40", "ftse100", "ibex35", "ftsemib", "aex", "smi", "omxs30", "obx", "omxc25",
              "bel20", "omxh25", "psi20", "iseq20"]

SUFIJO_INDICE = {
    "tsx60": "TO", "nikkei225": "T", "hsi": "HK", "kospi200": "KS", "nifty50": "NS", "asx200": "AX",
    "dax": "DE", "cac40": "PA", "ftse100": "L", "ibex35": "MC", "ftsemib": "MI", "aex": "AS", "smi": "SW",
    "omxs30": "ST", "obx": "OL", "omxc25": "CO", "bel20": "BR", "omxh25": "HE", "psi20": "LS", "iseq20": "IR",
}
# sufijos alternativos que se prueban si el principal no tiene datos
ALTERNATIVOS = {"cac40": ["AS", "BR"], "aex": ["PA", "BR"], "bel20": ["AS", "PA"], "iseq20": ["L"],
                "psi20": ["AS"], "ftse100": ["AS", "IR"], "smi": ["ST"], "omxh25": ["ST"], "omxc25": ["ST"],
                "obx": ["ST"], "dax": ["AS", "F"]}
BOLSA_SUFIJO = {
    "london stock exchange": "L", "frankfurt stock exchange": "DE", "six swiss exchange": "SW",
    "nasdaq stockholm": "ST", "borsa italiana": "MI", "bolsa de madrid": "MC", "nasdaq copenhagen": "CO",
    "warsaw stock exchange": "WA", "nasdaq helsinki": "HE", "euronext athens": "AT", "wiener börse": "VI",
}
EURONEXT_PAIS = {"france": "PA", "netherlands": "AS", "belgium": "BR", "portugal": "LS", "ireland": "IR",
                 "norway": "OL", "italy": "MI"}
PAIS_SUFIJO = {"TO": "CA", "T": "JP", "HK": "HK", "KS": "KR", "NS": "IN", "AX": "AU", "DE": "DE", "F": "DE",
               "PA": "FR", "L": "GB", "MC": "ES", "MI": "IT", "AS": "NL", "SW": "CH", "ST": "SE", "OL": "NO",
               "CO": "DK", "BR": "BE", "HE": "FI", "LS": "PT", "IR": "IE", "VI": "AT", "WA": "PL", "AT": "GR",
               "TW": "TW"}

# Cambios de ticker en el S&P 500 que el histórico de fja05680 no recoge (ticker antiguo -> actual en Yahoo)
RENOMBRADOS_SP500 = {
    "FB": "META", "ANTM": "ELV", "BLL": "BALL", "ABC": "COR", "PKI": "RVTY", "WLTW": "WTW", "FLT": "CPAY",
    "CDAY": "DAY", "PEAK": "DOC", "RE": "EG", "HCP": "DOC", "COG": "CTRA", "NLOK": "GEN", "SYMC": "GEN",
    "FBHS": "FBIN", "JEC": "J", "HRS": "LHX", "CBS": "PARA", "VIAC": "PARA", "UTX": "RTX", "PCLN": "BKNG",
    "DWDP": "DD", "BBT": "TFC", "ADS": "BFH", "LB": "BBWI", "HFC": "DINO", "PX": "LIN",
    "DISCA": "WBD", "SQ": "XYZ", "CTL": "LUMN", "GPS": "GAP", "TMK": "GL", "BK": "BNY", "FI": "FISV",
}
# Tickers antiguos de otros índices que hoy cotizan con otro código (misma empresa)
ALIAS = {
    "FP.PA": "TTE.PA", "EI.PA": "EL.PA", "GSZ.PA": "ENGI.PA", "EAD.PA": "AIR.PA", "PP.PA": "KER.PA",
    "UL.PA": "URW.PA", "UL.AS": "URW.PA", "URW.AS": "URW.PA", "LHN.SW": "HOLN.SW", "LHN.PA": "HOLN.SW",
    "ROG.SW": "RO.SW", "BLT.L": "BHP.L", "RDSA.AS": "SHELL.AS", "RDSA.L": "SHEL.L", "RDSB.L": "SHEL.L",
    "AH.AS": "AD.AS", "DAI.DE": "MBG.DE", "CUK.L": "CCL.L", "GSZ.BR": "ENGI.PA", "DSM.AS": "DSFIR.AS",
    "SHB-A.ST": "SHB-A.ST", "STL.OL": "EQNR.OL", "MHG.OL": "MOWI.OL", "TL5.MC": "MFEB.MI",
    "GAS.MC": "NTGY.MC", "REE.MC": "RED.MC", "FCA.MI": "STLAM.MI", "F.MI": "STLAM.MI", "FNC.MI": "LDO.MI",
    "SGRE.MC": "SGRE.MC", "BELG.BR": "PROX.BR", "DELB.BR": "AD.AS", "HDFC.NS": "HDFCBANK.NS",
    "ZOMATO.NS": "ETERNAL.NS", "LTIM.NS": "LTIM.NS",
}


def normalizar(nombre):
    s = unicodedata.normalize("NFKD", nombre or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    quitar = {"plc", "ag", "sa", "se", "nv", "n", "v", "inc", "corp", "corporation", "holdings", "holding", "group",
              "ltd", "limited", "co", "company", "the", "asa", "ab", "oyj", "spa", "s", "p", "a", "class", "b",
              "kgaa", "and", "de", "of", "ord", "shares", "reg", "sab", "kk", "plc.", "cv", "bhd", "tbk"}
    return " ".join(w for w in s.split() if w not in quitar)


# ---------------------------------------------------------------------------
# Wikipedia
def leer_instantaneas(carpeta):
    """{indice: [(fecha, filas)]} con las versiones guardadas por explorar_wiki.py."""
    res = collections.defaultdict(list)
    filas = [l.split("|") for l in open(os.path.join(carpeta, "resumen.txt"), encoding="utf-8").read().split("\n")
             if l.count("|") >= 6]
    cache = {}
    for ind, (lang, pag, tam, fn) in INDICES.items():
        for lg, pg, fecha, ts, rid, fich, n in filas:
            if (lg, pg) != (lang, pag):
                continue
            if fich not in cache:
                cache[fich] = extraer(ind, gzip.open(os.path.join(carpeta, fich), "rt", encoding="utf-8").read())
            res[ind].append((pd.Timestamp(fecha), cache[fich]))
    return res


def completar_codigos(inst, tam):
    """Rellena el código de las versiones que solo traen nombres, con los nombres de las versiones que sí lo traen.
    Devuelve solo las versiones válidas (al menos el 80 % del tamaño del índice con código)."""
    dicc = {}
    for _, filas in inst:
        for f in filas:
            if f["codigo"] and f["nombre"]:
                dicc.setdefault(normalizar(f["nombre"]), f["codigo"])
    validas = []
    for fecha, filas in inst:
        nuevas = []
        for f in filas:
            f = dict(f)
            if not f["codigo"]:
                f["codigo"] = dicc.get(normalizar(f["nombre"]), "")
            if f["codigo"]:
                nuevas.append(f)
        if len(nuevas) >= 0.8 * tam and len(nuevas) >= 0.8 * len(filas):
            validas.append((fecha, nuevas))
    return validas


def candidatos_yahoo(ind, f):
    """Tickers de Yahoo que se prueban, en orden, para una fila de un índice."""
    res = _candidatos(ind, f)
    return [ALIAS[t] for t in res if t in ALIAS] + [t for t in res if t not in ALIAS]


def _candidatos(ind, f):
    if re.fullmatch(r"(SSE|CSE|HEX)\d+", f["codigo"]):  # identificador interno de Nasdaq Nordic: se busca por nombre
        return []
    cod = re.sub(r"^[A-Za-z ]+:\s*", "", f["codigo"].strip())  # "FWB: ADS" -> "ADS"
    cod = cod.split(",")[0].split(" / ")[0].strip()
    if ind == "stoxx600":
        b = f["bolsa"].lower()
        if "euronext" in b and "athens" not in b:
            suf = EURONEXT_PAIS.get(f["pais"].lower(), "PA")
        else:
            suf = BOLSA_SUFIJO.get(b, "")
        if not suf:
            return []
        alt = []
    else:
        suf, alt = SUFIJO_INDICE[ind], ALTERNATIVOS.get(ind, [])
    if re.search(r"\.[A-Z]{1,2}$", cod) and cod.rsplit(".", 1)[1] in PAIS_SUFIJO:
        return [cod.replace(" ", "-")]  # ya viene como ticker de Yahoo
    if ind == "hsi":
        cod = cod.zfill(4)
    elif ind == "kospi200":
        cod = cod.zfill(6)
    elif ind == "nikkei225":
        cod = cod[:4]
    base = cod.rstrip(".").replace(" ", "-")
    variantes = [base]
    if "." in base:
        variantes += [base.replace(".", "-"), base.replace(".", "")]
    if suf == "L" and "-" not in base and base.endswith(("A", "B")) and len(base) > 3:
        variantes.append(base[:-1] + "-" + base[-1])
    res = []
    for s in [suf] + alt:
        for v in variantes:
            t = f"{v}.{s}"
            if t not in res:
                res.append(t)
    return res


# ---------------------------------------------------------------------------
# S&P 500
def sp500_tramos(carpeta):
    h = pd.read_csv(os.path.join(carpeta, "S&P 500 Historical Components & Changes (Updated).csv"))
    h["date"] = pd.to_datetime(h["date"])
    h = h[h["date"] >= "2013-01-01"].sort_values("date")
    fechas = list(h["date"])
    conj = [set(x.split(",")) for x in h["tickers"]]
    tramos = []
    abiertos = {}
    for i, (d, s) in enumerate(zip(fechas, conj)):
        for t in s:
            abiertos.setdefault(t, d)
        for t in list(abiertos):
            if t not in s:
                tramos.append((t, abiertos.pop(t), d - pd.Timedelta(days=1)))
    ultima = fechas[-1]
    for t, d0 in abiertos.items():
        tramos.append((t, d0, None))
    return tramos, ultima


def yahoo_sp(t):
    t = RENOMBRADOS_SP500.get(t, t)
    return t.replace(".", "-")


# ---------------------------------------------------------------------------
# Yahoo
def comprobar_yahoo(tickers, inicio="2013-06-01"):
    """{ticker: número de cierres} para los que Yahoo devuelve datos (con reintentos de bolsa.datos)."""
    sys.path.insert(0, RAIZ)
    from bolsa.datos import _descargar_yahoo
    if not tickers:
        return {}
    crudo = _descargar_yahoo(sorted(set(tickers)), inicio, rondas=2)
    c = crudo.get("close", pd.DataFrame())
    return {t: int(c[t].notna().sum()) for t in c.columns if c[t].notna().sum() > 0}


def monedas_yahoo(tickers):
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor

    import time

    def una(t):
        for i in range(2):
            try:
                tk = yf.Ticker(t)
                tk.history(period="5d")
                mo = tk.history_metadata.get("currency", "")
                if mo:
                    return t, mo
            except Exception:
                pass
            time.sleep(2 * (i + 1))
        return t, ""
    with ThreadPoolExecutor(4) as ex:
        res = dict(ex.map(una, sorted(tickers)))
    print(f"  moneda conocida en {sum(1 for v in res.values() if v)} de {len(res)}")
    return res


# ---------------------------------------------------------------------------
SECTORES = [  # (palabras clave en inglés, sector) en orden de prioridad
    (r"semiconductor", "Semiconductores"),
    (r"software|internet|interactive media|it services|information technology services", "Software"),
    (r"aerospace|defen[cs]e", "Defensa"),
    (r"bank|banking", "Banca"),
    (r"insurance|insurer", "Seguros"),
    (r"payment|transaction", "Pagos"),
    (r"pharma|biotech|drug|life science|health|medical", "Farmacia"),
    (r"oil|gas|petroleum|energy|coal", "Petróleo"),
    (r"gold|precious", "Oro"),
    (r"mining|metals|steel|nonferrous|basic materials|materials|chemical|paper|glass|rubber", "Minería"),
    (r"electric power|utilit|electricity|power", "Eléctricas"),
    (r"telecom|communication|wireless", "Telecom"),
    (r"auto|car|tire|tyre", "Automóvil"),
    (r"airline|air transport|railway|rail|bus|marine|shipping|logistics|transport|freight", "Transporte"),
    (r"construction|infrastructure|toll|airport", "Infraestructuras"),
    (r"beverage|brewer|drink|tobacco", "Bebidas"),
    (r"luxury|apparel|textile|personal goods", "Lujo"),
    (r"retail|distribution|trading compan|wholesale|consumer cyclical|commerce", "Distribución"),
    (r"food|consumer|household|staples|leisure|travel|hotel|restaurant|media|services", "Consumo"),
    (r"tech|electronic|precision|hardware|computer", "Tecnología"),
    (r"real estate|propert|reit", "Inmobiliario"),
    (r"financ|securities|investment|capital markets|asset|brokerage", "Servicios financieros"),
    (r"industr|machinery|manufactur|engineering|electrical|equipment|shipbuilding|conglomerate|commerce & industry",
     "Industria"),
]


GRANDES_SECTORES = [  # sectores amplios tipo GICS, a partir de la clasificación que trae cada índice
    (r"utilit|electric power|electricity|^gas$|water|power", "Eléctricas y agua"),
    (r"real estate|propert|reit", "Inmobiliario"),
    (r"bank|insur|financ|securities|investment|capital market|asset|brokerage|payment", "Financiero"),
    (r"health|pharma|biotech|medical|life science", "Salud"),
    (r"oil|gas|petroleum|energy|coal", "Energía"),
    (r"material|mining|metal|steel|chemical|paper|pulp|glass|rubber|nonferrous|gold|basic resources|forest",
     "Materiales"),
    (r"\bit\b|information tech|technology|semiconductor|software|electronic|electric machinery|precision|"
     r"hardware|computer", "Tecnología"),
    (r"communication|telecom|media|internet|interactive", "Comunicaciones"),
    (r"staples|food|beverage|tobacco|household|personal care|grocery|fishery|drug", "Consumo básico"),
    (r"discretionary|cyclical|consumer|retail|auto|apparel|textile|leisure|travel|hotel|restaurant|luxury|"
     r"personal goods", "Consumo discrecional"),
    (r"industr|machinery|construction|engineering|transport|airline|air |rail|marine|shipbuilding|aerospace|"
     r"defen|heavy|logistics|trading compan|services|conglomerate", "Industria"),
]
DESDE_ES = {"Banca": "Financiero", "Seguros": "Financiero", "Pagos": "Financiero", "Servicios financieros": "Financiero",
            "Farmacia": "Salud", "Petróleo": "Energía", "Minería": "Materiales", "Oro": "Materiales",
            "Semiconductores": "Tecnología", "Software": "Tecnología", "Tecnología": "Tecnología",
            "Telecom": "Comunicaciones", "Eléctricas": "Eléctricas y agua", "Bebidas": "Consumo básico",
            "Distribución": "Consumo básico", "Consumo": "Consumo discrecional", "Lujo": "Consumo discrecional",
            "Automóvil": "Consumo discrecional", "Industria": "Industria", "Defensa": "Industria",
            "Transporte": "Industria", "Infraestructuras": "Industria", "Inmobiliario": "Inmobiliario"}


def sector_amplio(texto, sector_es_detallado=""):
    s = (texto or "").lower()
    for pat, sec in GRANDES_SECTORES:
        if re.search(pat, s):
            return sec
    return DESDE_ES.get(sector_es_detallado, "Otros")


def sector_es(texto):
    s = (texto or "").lower()
    for pat, sec in SECTORES:
        if re.search(pat, s):
            return sec
    return "Otros"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--sp500", required=True)
    a = ap.parse_args()

    inst = leer_instantaneas(a.wiki)
    filas_ind = {}   # indice -> [(fecha, [fila con candidatos])]
    todos_cand = set()
    for ind in HISTORICOS + ["sp500"]:
        if ind not in inst:
            continue
        tam = INDICES[ind][2]
        validas = completar_codigos(sorted(inst[ind], key=lambda x: x[0]), tam)
        if ind == "sp500":  # de Wikipedia solo se usa la lista actual
            validas = validas[-1:]
        lst = []
        for fecha, filas in validas:
            for f in filas:
                f["cand"] = [yahoo_sp(f["codigo"])] if ind == "sp500" else candidatos_yahoo(ind, f)
                todos_cand.update(f["cand"])
            lst.append((fecha, filas))
        filas_ind[ind] = lst
        print(f"{ind}: {len(lst)} versiones válidas de {len(inst[ind])}", flush=True)

    sp_tramos, sp_ultima = sp500_tramos(a.sp500)
    sp_cand = {t: yahoo_sp(t) for t, _, _ in sp_tramos}
    todos_cand.update(sp_cand.values())

    grandes = pd.read_csv(os.path.join(RAIZ, "universos", "grandes.csv"))
    todos_cand.update(grandes.ticker)

    # primero el candidato principal de cada fila; las alternativas, solo para las filas que fallan
    principales = set(sp_cand.values()) | set(grandes.ticker)
    for lst in filas_ind.values():
        for _, filas in lst:
            for f in filas:
                if f["cand"]:
                    principales.add(f["cand"][0])
    print(f"Comprobando {len(principales)} tickers en Yahoo...", flush=True)
    con_datos = comprobar_yahoo(principales)
    resto = set()
    for lst in filas_ind.values():
        for _, filas in lst:
            for f in filas:
                if f["cand"] and not any(t in con_datos for t in f["cand"]):
                    resto.update(f["cand"][1:])
    resto -= principales
    print(f"Comprobando {len(resto)} alternativas...", flush=True)
    con_datos.update(comprobar_yahoo(resto))

    # nombres -> ticker con datos (para tickers antiguos que cambiaron de código); primero las versiones recientes
    por_nombre = {}
    for ind, lst in filas_ind.items():
        for fecha, filas in reversed(lst):
            for f in filas:
                ok = [t for t in f["cand"] if t in con_datos]
                if ok and f["nombre"]:
                    por_nombre.setdefault(normalizar(f["nombre"]), ok[0])
    palabras = [(set(k.split()), t) for k, t in por_nombre.items() if k]

    def buscar_nombre(ind, nombre):
        n = normalizar(nombre)
        if n in por_nombre:
            return por_nombre[n]
        q = set(n.split())
        if not q:
            return None
        sufs = {SUFIJO_INDICE.get(ind)} | set(ALTERNATIVOS.get(ind, []))
        hits = {t for w, t in palabras if (q <= w or w <= q) and t.rsplit(".", 1)[-1] in sufs}
        return hits.pop() if len(hits) == 1 else None

    info = {}           # ticker -> dict(nombre, sector, indices)
    tramos = []         # (ticker, indice, desde, hasta)
    sin_datos = collections.defaultdict(set)
    resumen = collections.defaultdict(lambda: collections.Counter())

    def elegir(ind, f):
        ok = [t for t in f["cand"] if t in con_datos]
        if ok:
            return ok[0]
        t = buscar_nombre(ind, f["nombre"])
        return t if t in con_datos else None

    for ind, lst in filas_ind.items():
        if ind == "sp500":
            continue
        fechas = [f for f, _ in lst]
        miembros = []
        for fecha, filas in lst:
            s = set()
            for f in filas:
                t = elegir(ind, f)
                anio = fecha.year
                resumen[(ind, anio)]["total"] += 1
                if t is None:
                    sin_datos[ind].add(f"{f['codigo']} ({f['nombre']})")
                    continue
                resumen[(ind, anio)]["con_datos"] += 1
                s.add(t)
                d = info.setdefault(t, dict(nombre=f["nombre"], sector="", indices=set()))
                d["indices"].add(ind)
                if f.get("sector") and not re.fullmatch(r"[\d?]*", f["sector"]):
                    d["sector"] = f["sector"]
                if fecha == fechas[-1] and f["nombre"]:
                    d["nombre"] = f["nombre"]
            miembros.append(s)
        # una acción que falta en una sola versión y está en la anterior y la siguiente se da por dentro
        # (suele ser un error de edición de Wikipedia, no una salida y vuelta en tres meses)
        for i in range(1, len(miembros) - 1):
            miembros[i] = miembros[i] | (miembros[i - 1] & miembros[i + 1])
        # tramos: dentro desde la versión en que aparece hasta la víspera de la primera en que falta
        abiertos = {}
        for i, (fecha, s) in enumerate(zip(fechas, miembros)):
            for t in s:
                abiertos.setdefault(t, fecha)
            for t in list(abiertos):
                if t not in s:
                    tramos.append((t, ind, abiertos.pop(t), fecha - pd.Timedelta(days=1)))
        for t, d0 in abiertos.items():
            tramos.append((t, ind, d0, None))

    # S&P 500 histórico (fja05680) y lista actual de Wikipedia a partir de su última fecha
    actual_sp = {}
    if "sp500" in filas_ind:
        for f in filas_ind["sp500"][-1][1]:
            actual_sp[f["cand"][0]] = f
    for t0, d0, d1 in sp_tramos:
        t = sp_cand[t0]
        anios = range(max(d0.year, 2014), (d1 or HOY).year + 1)
        for an in anios:
            resumen[("sp500", an)]["total"] += 1
        if t not in con_datos:
            sin_datos["sp500"].add(t0)
            continue
        for an in anios:
            resumen[("sp500", an)]["con_datos"] += 1
        if d1 is None and t not in actual_sp and actual_sp:
            d1 = HOY - pd.Timedelta(days=1)  # salió después de la última fecha de fja05680
        tramos.append((t, "sp500", d0, d1))
        f = actual_sp.get(t, {})
        d = info.setdefault(t, dict(nombre=f.get("nombre", t0), sector=f.get("sector", ""), indices=set()))
        d["indices"].add("sp500")
    for t, f in actual_sp.items():
        if t in con_datos and not any(x[0] == t and x[1] == "sp500" and x[3] is None for x in tramos):
            tramos.append((t, "sp500", sp_ultima, None))
            d = info.setdefault(t, dict(nombre=f["nombre"], sector=f.get("sector", ""), indices=set()))
            d["indices"].add("sp500")

    # lista de grandes: dentro solo desde hoy si no está en ningún índice (en el backtest no cuenta)
    abiertos_hoy = {x[0] for x in tramos if x[3] is None}
    for t, n, p, s in zip(grandes.ticker, grandes.nombre, grandes.pais, grandes.sector):
        if t not in con_datos:
            continue
        d = info.setdefault(t, dict(nombre=n, sector="", indices=set()))
        d["nombre"], d["sector_es"] = n, s
        d["indices"].add("grandes")
        if t not in abiertos_hoy:
            tramos.append((t, "grandes", HOY, None))

    # tabla de tramos
    pt = pd.DataFrame(tramos, columns=["ticker", "indice", "desde", "hasta"])
    pt["desde"] = pt["desde"].dt.date.astype(str)
    pt["hasta"] = pt["hasta"].apply(lambda x: "" if x is None or pd.isna(x) else str(pd.Timestamp(x).date()))
    pt = pt.sort_values(["ticker", "indice", "desde"])
    pt.to_csv(os.path.join(RAIZ, "universos", "pertenencia.csv"), index=False)

    actuales = set(pt.loc[(pt.hasta == "") & pt.indice.isin(ACTUALES + ["grandes"]), "ticker"])
    # la moneda solo es dudosa en Londres (peniques, libras, dólares o euros); el resto va por el sufijo
    dudosos = [t for t in info if t.endswith(".L")]
    print(f"Consultando la moneda de {len(dudosos)} tickers de Londres...", flush=True)
    monedas = monedas_yahoo(dudosos)
    filas = []
    for t, d in sorted(info.items()):
        suf = t.rsplit(".", 1)[1] if "." in t else ""
        sec = d.get("sector_es") or sector_es(d["sector"] + " " + d["nombre"])
        filas.append(dict(ticker=t, nombre=d["nombre"], pais=PAIS_SUFIJO.get(suf, "US"),
                          sector=sec, sector_amplio=sector_amplio(d["sector"], sec),
                          clasificacion=d["sector"],
                          moneda=monedas.get(t, ""), actual=int(t in actuales),
                          indices=" ".join(sorted(d["indices"]))))
    am = pd.DataFrame(filas)
    am.to_csv(os.path.join(RAIZ, "universos", "amplio.csv"), index=False)

    # informe
    lin = [f"# Universo amplio ({HOY.date()})", "",
           f"Acciones en la lista actual: {int(am.actual.sum())}. Acciones con algún tramo desde 2014: {len(am)}.", "",
           "Cobertura: miembros de cada año que tienen precios en Yahoo (los que no, no se pueden comprar en el backtest).",
           "", "| Índice | " + " | ".join(str(x) for x in range(2014, HOY.year + 1)) + " |",
           "|---|" + "---|" * (HOY.year - 2013)]
    for ind in ["sp500"] + HISTORICOS:
        celdas = []
        for an in range(2014, HOY.year + 1):
            c = resumen.get((ind, an))
            celdas.append(f"{100 * c['con_datos'] / c['total']:.0f} %" if c and c["total"] else "")
        lin.append(f"| {ind} | " + " | ".join(celdas) + " |")
    lin += ["", "Primera versión válida de Wikipedia por índice:", ""]
    for ind, lst in filas_ind.items():
        if lst:
            lin.append(f"- {ind}: {lst[0][0].date()} ({len(lst)} versiones)")
    lin += ["", "Sin datos en Yahoo (no se pueden comprar):", ""]
    for ind, s in sin_datos.items():
        lin.append(f"- {ind} ({len(s)}): " + ", ".join(sorted(s)))
    open(os.path.join(RAIZ, "universos", "informe_universo.md"), "w", encoding="utf-8").write("\n".join(lin) + "\n")
    print("\n".join(lin[:40]))


if __name__ == "__main__":
    main()
