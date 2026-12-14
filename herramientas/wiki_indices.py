"""Extrae la composición de cada índice de las versiones guardadas de Wikipedia (wikitext).

Para cada página y fecha devuelve una lista de (código, nombre). El código es el que trae Wikipedia
(símbolo en bolsa, número de Tokio o Hong Kong...); la conversión al ticker de Yahoo va aparte.
"""
import re

import wikitextparser as wtp

CABECERAS_CODIGO = re.compile(r"ticker|symbol|^code$|^codice|epic|mnem|kürzel|^code |código|etiqueta|símbolo|"
                              r"股份代號|証券コード", re.I)
CABECERAS_NOMBRE = re.compile(r"company|société|empresa|società|^nome$|^name$|aktiengesellschaft|名稱|銘柄", re.I)
CABECERAS_SECTOR = re.compile(r"sector|industry|supersector|branche|settore|secteur|gics|sub-index|classification", re.I)
CABECERAS_BOLSA = re.compile(r"main listing|exchange", re.I)
CABECERAS_PAIS = re.compile(r"^country$|^pa[ií]s$", re.I)


def limpiar(celda):
    """Texto visible de una celda: sin referencias, enlaces ni plantillas de formato."""
    if celda is None:
        return ""
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", celda, flags=re.S)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    # plantillas de bolsa: {{FWB link|ADS}}, {{Euronext|AI}}, {{TSX link|RY}}, {{SEHK|5}}...
    s = re.sub(r"\{\{\s*(?:flag|flagicon|flagcountry)[^}]*\}\}", "", s, flags=re.I)
    s = re.sub(r"\{\{[^|{}]*\|([^{}]*)\}\}", lambda m: m.group(1).split("|")[0], s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\]", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"'{2,}", "", s)
    s = s.replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", s).strip()


def tablas(texto):
    try:
        t = wtp.parse(texto)
    except Exception:
        return []
    res = []
    for tb in t.tables:
        try:
            d = tb.data()
        except Exception:
            continue
        if len(d) >= 2:
            res.append(d)
    return res


def _pais_bandera(celda):
    m = re.search(r"\{\{\s*flag(?:icon|country)?\s*\|\s*([^|}]+)", celda or "", flags=re.I)
    return m.group(1).strip() if m else ""


def tabla_componentes(texto, tam):
    """La tabla con columna de código y entre 0,6 y 1,6 veces el tamaño del índice.

    Devuelve una lista de dict(codigo, nombre, sector, bolsa, pais)."""
    mejor = None
    for orden, d in enumerate(tablas(texto)):
        n = len(d) - 1
        if not (0.6 * tam <= n <= 1.6 * tam):
            continue
        cab = [limpiar(c) for c in d[0]]
        ic = next((i for i, c in enumerate(cab) if CABECERAS_CODIGO.search(c) and "isin" not in c.lower()), None)
        inn = next((i for i, c in enumerate(cab) if CABECERAS_NOMBRE.search(c)), None)
        if ic is None and inn is None:
            continue
        ise = next((i for i, c in enumerate(cab) if CABECERAS_SECTOR.search(c) and i not in (ic, inn)), None)
        ib = next((i for i, c in enumerate(cab) if CABECERAS_BOLSA.search(c) and i not in (ic, inn)), None)
        ip = next((i for i, c in enumerate(cab) if CABECERAS_PAIS.search(c)), None)

        def col(r, i):
            return limpiar(r[i]) if i is not None and i < len(r) else ""
        filas = []
        for r in d[1:]:
            fila = dict(codigo=col(r, ic), nombre=col(r, inn), sector=col(r, ise), bolsa=col(r, ib),
                        pais=col(r, ip) or _pais_bandera(r[ip] if ip is not None and ip < len(r) else ""))
            if fila["codigo"] or fila["nombre"]:
                filas.append(fila)
        punt = (ic is not None, -orden)  # la primera tabla con columna de código
        if mejor is None or punt > mejor[0]:
            mejor = (punt, filas)
    return mejor[1] if mejor else []


def codigos_plantilla(texto, patron):
    return re.findall(patron, texto, flags=re.I)


# ---------------------------------------------------------------------------
# Un extractor por índice. Cada uno devuelve [(código, nombre)].
def _nikkei(texto):
    res, sector = [], ""
    for linea in texto.split("\n"):
        h = re.match(r"^===\s*(.*?)\s*===\s*$", linea)
        if h:
            sector = h.group(1)
        m = re.search(r"\{\{\s*tyo2?\s*\|\s*(\d{4})", linea, flags=re.I)
        if m and linea.lstrip().startswith("*"):
            nom = limpiar(re.sub(r"\(\s*\{\{.*", "", linea.lstrip("*")))
            res.append(dict(codigo=m.group(1), nombre=nom, sector=sector, bolsa="", pais="Japan"))
    return res


def _hsi(texto):
    res = []
    for linea in texto.split("\n"):
        s = linea.strip()
        m = re.match(r"\*\s*(\d{1,5})\s+(.*)", s)
        if m:
            res.append(dict(codigo=m.group(1), nombre=limpiar(m.group(2)), sector="", bolsa="", pais="Hong Kong"))
            continue
    if len(res) >= 40:
        return res
    return tabla_componentes(texto, 80)


INDICES = {
    # clave: (idioma, página, tamaño, extractor o None para tabla)
    "tsx60": ("en", "S&P/TSX 60", 60, None),
    "nikkei225": ("en", "Nikkei 225", 225, _nikkei),
    "hsi": ("en", "Hang Seng Index", 60, _hsi),
    "nifty50": ("en", "NIFTY 50", 50, None),
    "asx200": ("en", "S&P/ASX 200", 200, None),
    "kospi200": ("en", "KOSPI 200", 200, None),
    "dax": ("en", "DAX", 30, None),
    "cac40": ("en", "CAC 40", 40, None),
    "ftse100": ("en", "FTSE 100 Index", 100, None),
    "ibex35": ("es", "IBEX 35", 35, None),
    "ftsemib": ("it", "FTSE MIB", 40, None),
    "aex": ("en", "AEX index", 25, None),
    "smi": ("en", "Swiss Market Index", 20, None),
    "omxs30": ("en", "OMX Stockholm 30", 30, None),
    "obx": ("en", "OBX Index", 25, None),
    "omxc25": ("en", "OMX Copenhagen 25", 25, None),
    "bel20": ("en", "BEL 20", 20, None),
    "omxh25": ("en", "OMX Helsinki 25", 25, None),
    "psi20": ("en", "PSI-20", 20, None),
    "iseq20": ("en", "ISEQ 20", 20, None),
    "stoxx600": ("en", "STOXX Europe 600", 600, None),
    "sp500": ("en", "List of S&P 500 companies", 500, None),
}


def extraer(indice, texto):
    lang, pag, tam, fn = INDICES[indice]
    return fn(texto) if fn else tabla_componentes(texto, tam)
