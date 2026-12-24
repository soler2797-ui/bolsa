"""Información externa para la simulación diaria: noticias, analistas, resultados y posts de Trump.

Cada día (después de descargar precios) se guarda en estado/externos/:
  noticias.csv     titulares de Yahoo de las acciones que interesan, con su tono (FinBERT: -1 negativo, +1 positivo)
  analistas.csv    foto del día: precio objetivo medio y recomendaciones de los analistas
  resultados.csv   últimas fechas de resultados con beneficio esperado y real
  trump.csv        posts de Trump (trumpstruth.org) con tono y los países, sectores y empresas que menciona

"Las que interesan" son las posiciones abiertas de todas las estrategias de selección y las 40 primeras de
momentum_amplio y puntuacion_fija_amplio. Solo hay histórico desde el día en que se empezó a guardar, así que
estas señales no se pueden probar en el backtest: se miden en la simulación diaria.
"""
import datetime as dt
import html
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

import config

UA = {"User-Agent": "Mozilla/5.0 (bolsa-simulador; github.com/soler2797-ui/bolsa)"}
CARPETA = "externos"

# Palabras de los posts que se asocian a países (sufijo de Yahoo o "US") y a sectores amplios
PAISES = {
    "CN": r"\bchin(a|ese)\b|\bbeijing\b|\bxi jinping\b", "HK": r"\bhong kong\b",
    "JP": r"\bjapan(ese)?\b|\btokyo\b", "KR": r"\bkorea(n)?\b|\bseoul\b", "IN": r"\bindia(n)?\b|\bmodi\b",
    "CA": r"\bcanad(a|ian)\b|\btrudeau\b|\bcarney\b", "MX": r"\bmexic(o|an)\b",
    "EU": r"\beuropean union\b|\bthe eu\b|\beurope(an)?\b|\bbrussels\b", "DE": r"\bgerman(y)?\b",
    "FR": r"\bfranc(e|e's)\b|\bfrench\b|\bmacron\b", "GB": r"\bunited kingdom\b|\bbritain\b|\bbritish\b|\bu\.k\.\b",
    "CH": r"\bswitzerland\b|\bswiss\b", "AU": r"\baustralia(n)?\b", "TW": r"\btaiwan(ese)?\b",
    "ES": r"\bspain\b|\bspanish\b", "IT": r"\bital(y|ian)\b",
}
SECTORES = {
    "Tecnología": r"\bchips?\b|\bsemiconductor|\bai\b|artificial intelligence|\bnvidia\b|\btech\b",
    "Salud": r"\bdrug|\bpharma|\bmedicine|\bvaccine|\bhealth ?care\b",
    "Energía": r"\boil\b|\bgas\b|\bdrill|\benergy\b|\bopec\b|\bpipeline",
    "Materiales": r"\bsteel\b|\balumin(i)?um\b|\bcopper\b|\blumber\b|\brare earth|\bcritical minerals?\b|\blithium\b",
    "Financiero": r"\bbanks?\b|\bbanking\b|\binterest rates?\b|\bthe fed\b|\bpowell\b|\bcrypto|\bbitcoin\b",
    "Consumo discrecional": r"\bcars?\b|\bauto(mobile|s)?\b|\bev\b|\belectric vehicles?\b",
    "Industria": r"\bdefen[cs]e\b|\bmilitary\b|\bshipbuilding\b|\baircraft\b|\bboeing\b",
}
ARANCELES = r"\btariffs?\b|\btrade war\b|\bsanctions?\b|\bduties\b|\bembargo\b|\bexport controls?\b|\bban\b"
# Palabras corrientes que coinciden con el principio del nombre de alguna empresa y no la identifican
COMUNES = set("""great american america united national general first new energy power world global golden
state states international royal standard capital central western eastern southern northern pacific atlantic
china japan korea india canada europe european british swiss french german security secure trust heritage
liberty freedom victory patriot eagle summit alpha beta prime premier universal public smart future service
services home sun star north south east west best real true good total fair free fortune legacy legal
medical health life love peace people city country market markets money bank banks first mutual federal
republic democrat democrats president white house news media digital data simply citizen citizens champion
nation nations patriot""".split())


def _ruta(carpeta_estado, nombre):
    os.makedirs(os.path.join(carpeta_estado, CARPETA), exist_ok=True)
    return os.path.join(carpeta_estado, CARPETA, nombre)


def _anadir(ruta, df, clave):
    if df is None or not len(df):
        return
    if os.path.exists(ruta):
        viejo = pd.read_csv(ruta, dtype=str)
        df = pd.concat([viejo, df.astype(str)]).drop_duplicates(clave, keep="last")
    df.to_csv(ruta, index=False)


# ---------------------------------------------------------------------------
_MODELO = None


def tono(textos):
    """Tono de cada texto con FinBERT: prob. positiva - prob. negativa (entre -1 y 1). None si no hay modelo."""
    global _MODELO
    if not textos:
        return []
    if _MODELO is None:
        try:
            from transformers import pipeline
            _MODELO = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)
        except Exception as e:
            print(f"  aviso: FinBERT no disponible: {e}")
            _MODELO = False
    if _MODELO is False:
        return [None] * len(textos)
    res = []
    for i in range(0, len(textos), 32):
        for r in _MODELO([t[:1000] for t in textos[i:i + 32]]):
            p = {x["label"]: x["score"] for x in r}
            res.append(round(p.get("positive", 0) - p.get("negative", 0), 3))
    return res


# ---------------------------------------------------------------------------
def _palabras_nombre(nombre):
    quitar = {"inc", "corp", "corporation", "holdings", "group", "ltd", "limited", "plc", "co", "company", "the",
              "sa", "ag", "se", "nv", "ab", "asa", "oyj", "spa", "class", "and", "de", "bank", "international"}
    ws = [w for w in re.findall(r"[a-z0-9]+", (nombre or "").lower()) if w not in quitar and len(w) > 2]
    return ws[:2]


# Bancos que publican recomendaciones: sus titulares como analistas hablan de otras empresas o del mercado
BANCOS_ANALISTAS = {"0005.HK", "HSBA.L", "JPM", "GS", "MS", "C", "BAC", "WFC", "SCHW", "RJF", "JEF", "BARC.L", "STAN.L",
                    "UBSG.SW", "DBK.DE", "BNP.PA", "GLE.PA", "ACA.PA", "INGA.AS", "KBC.BR", "SAN.MC", "BBVA.MC",
                    "RY.TO", "BMO.TO", "TD.TO", "BNS.TO", "CM.TO", "NA.TO", "8604.T", "8411.T", "8306.T", "8316.T",
                    "MQG.AX", "SEB-A.ST", "DNB.OL", "DANSKE.CO", "NDA-FI.HE"}


def como_analista(t, titulo):
    """True si el titular cuenta lo que opina el banco sobre otros, no algo que le pasa al banco."""
    if t not in BANCOS_ANALISTAS:
        return False
    s = str(titulo).lower()
    if re.search(r"\b(upgraded|downgraded) (to|by|at)\b", s):
        return False  # la recomendación es sobre el propio banco
    return bool(re.search(r"\b(up|down)grade[sd]?\b|price target|initiates|coverage|s&p 500|stocks? to buy|stock picks", s))


def noticias(tickers, nombres, ruta):
    import yfinance as yf
    filas = []
    for t in tickers:
        try:
            items = yf.Ticker(t).get_news(count=15)
        except Exception:
            items = []
        base = t.split(".")[0].lower()
        claves = _palabras_nombre(nombres.get(t, "")) + ([base] if len(base) > 2 and not base.isdigit() else [])
        for it in items:
            c = it.get("content", it)
            titulo = c.get("title") or ""
            resumen = c.get("summary") or ""
            texto = f"{titulo}. {resumen}".lower()
            if claves and not any(re.search(rf"\b{re.escape(k)}\b", texto) for k in claves):
                continue  # Yahoo mezcla noticias de otras empresas: solo las que nombran a la acción
            if como_analista(t, titulo):
                continue
            fecha = c.get("pubDate") or c.get("providerPublishTime")
            filas.append(dict(id=c.get("id") or it.get("uuid"), ticker=t, fecha=str(fecha)[:19],
                              titulo=titulo[:300], fuente=(c.get("provider") or {}).get("displayName", "")))
        time.sleep(0.3)
    if not filas:
        return
    df = pd.DataFrame(filas)
    if os.path.exists(ruta):
        v = pd.read_csv(ruta, dtype=str)
        ya = set(zip(v.id, v.ticker))
        df = df[[x not in ya for x in zip(df.id.astype(str), df.ticker)]]
    if not len(df):
        return
    df["tono"] = tono(list(df.titulo))
    _anadir(ruta, df, ["id", "ticker"])  # una misma noticia puede ser de varias acciones
    print(f"  noticias nuevas: {len(df)}")


def analistas(tickers, ruta, hoy):
    import yfinance as yf
    filas = []
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            pt = tk.get_analyst_price_targets() or {}
            rec = tk.get_recommendations()
            r0 = rec.iloc[0].to_dict() if rec is not None and len(rec) else {}
            filas.append(dict(clave=f"{hoy}|{t}", fecha=hoy, ticker=t, precio=pt.get("current"),
                              objetivo_medio=pt.get("mean"), objetivo_alto=pt.get("high"), objetivo_bajo=pt.get("low"),
                              compra_fuerte=r0.get("strongBuy"), compra=r0.get("buy"), mantener=r0.get("hold"),
                              venta=r0.get("sell"), venta_fuerte=r0.get("strongSell")))
        except Exception:
            pass
        time.sleep(0.3)
    _anadir(ruta, pd.DataFrame(filas), "clave")


def resultados(tickers, ruta):
    import yfinance as yf
    filas = []
    for t in tickers:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=4)
        except Exception:
            ed = None
        if ed is not None and len(ed):
            for f, r in ed.iterrows():
                filas.append(dict(clave=f"{t}|{str(f)[:10]}", ticker=t, fecha=str(f)[:10],
                                  eps_estimado=r.iloc[0], eps_real=r.iloc[1],
                                  sorpresa_pct=r.iloc[2] if len(r) > 2 else None))
        time.sleep(0.3)
    _anadir(ruta, pd.DataFrame(filas), "clave")


def cambios_analistas(tickers, ruta):
    """Subidas y bajadas de recomendación (Yahoo solo las tiene de EE. UU. y Canadá)."""
    import yfinance as yf
    filas = []
    for t in tickers:
        if "." in t and not t.endswith(".TO"):
            continue
        try:
            ud = yf.Ticker(t).get_upgrades_downgrades()
        except Exception:
            ud = None
        if ud is not None and len(ud):
            ud = ud.reset_index()
            fcol = [c for c in ud.columns if "date" in c.lower()][0]
            ud = ud[pd.to_datetime(ud[fcol]) >= pd.Timestamp.today() - pd.Timedelta(days=120)]
            for _, r in ud.iterrows():
                filas.append(dict(clave=f"{t}|{r[fcol]}|{r.get('Firm', '')}", ticker=t, fecha=str(r[fcol])[:19],
                                  firma=r.get("Firm", ""), accion=r.get("Action", ""),
                                  de=r.get("FromGrade", ""), a=r.get("ToGrade", "")))
        time.sleep(0.3)
    _anadir(ruta, pd.DataFrame(filas), "clave")


def _leer_rss(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        raiz = ET.fromstring(r.read())
    res = []
    for it in raiz.iter():
        if it.tag.split("}")[-1] not in ("item", "entry"):
            continue
        campos = {c.tag.split("}")[-1]: (c.text or c.get("href") or "") for c in it}
        texto = campos.get("description") or campos.get("content") or campos.get("summary") or campos.get("title", "")
        texto = html.unescape(re.sub(r"<[^>]+>", " ", texto))
        res.append(dict(id=campos.get("guid") or campos.get("link") or campos.get("id"),
                        fecha=campos.get("pubDate") or campos.get("published") or campos.get("updated"),
                        texto=re.sub(r"\s+", " ", texto).strip()))
    return res


def trump(ruta, nombres):
    try:
        posts = _leer_rss("https://www.trumpstruth.org/feed")
    except Exception as e:
        print(f"  aviso: no se pudieron leer los posts de Trump: {e}")
        return
    df = pd.DataFrame(posts)
    if not len(df):
        return
    df["fecha"] = pd.to_datetime(df.fecha, utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
    if os.path.exists(ruta):
        df = df[~df.id.isin(set(pd.read_csv(ruta, dtype=str).id))]
    if not len(df):
        return
    # empresas: primera palabra del nombre (5 letras o más, no corriente) escrita con mayúscula en el post
    # (dos palabras si el nombre tiene dos: "Champion Iron", "James Hardie"; una si es una marca: "Nvidia")
    marcas = {}
    for t, n in nombres.items():
        ws = _palabras_nombre(n)
        if len(ws) >= 2:
            marcas.setdefault(" ".join(ws[:2]), t)
        elif ws and len(ws[0]) >= 5 and ws[0] not in COMUNES and not ws[0].isdigit():
            marcas.setdefault(ws[0], t)
    filas = []
    for _, r in df.iterrows():
        txt = (r.texto or "").lower()
        paises = [p for p, pat in PAISES.items() if re.search(pat, txt)]
        sectores = [s for s, pat in SECTORES.items() if re.search(pat, txt)]
        original = r.texto or ""
        empresas = sorted({t for w, t in marcas.items()
                           if re.search(rf"\b{re.escape(w.title())}\b|\b{re.escape(w.upper())}\b", original)})
        filas.append(dict(id=r.id, fecha=r.fecha, texto=(r.texto or "")[:600], aranceles=int(bool(re.search(ARANCELES, txt))),
                          paises=" ".join(paises), sectores="|".join(sectores), empresas=" ".join(empresas[:10])))
    out = pd.DataFrame(filas)
    out["tono"] = tono(list(out.texto))
    _anadir(ruta, out, "id")
    print(f"  posts de Trump nuevos: {len(out)}")


# ---------------------------------------------------------------------------
def interesantes(estados, estrategias, m, d, n=40):
    ts = set()
    for est in estados.values():
        ts |= set(est.get("posiciones", {}))
    for e in estrategias:
        if e.nombre in ("momentum_amplio", "puntuacion_fija_amplio"):
            try:
                cands = e.candidatos({"posiciones": {}, "pendientes": [], "extra": {}, "vendidas": {},
                                      "operaciones": []}, d, m, [t for t in e.validos(d) if t in m.close.columns])
                ts |= {c[0] for c in cands[:n]}
            except Exception as ex:
                print(f"  aviso: candidatos de {e.nombre}: {ex}")
    refs = {v[0] for v in config.REFERENCIAS.values()}
    return sorted(t for t in ts if t in m.close.columns and t not in refs and not t.startswith("^") and "=" not in t)


def actualizar(carpeta_estado, estados, estrategias, m, univ, d=None):
    """Descarga y guarda la información externa del día. No falla nunca: si algo no responde, se salta."""
    if not config.EXTERNOS.get("activo", True):
        return
    t0 = time.time()
    d = m.fechas[-1] if d is None else d
    hoy = str(dt.date.today())
    try:
        ts = interesantes(estados, estrategias, m, d)
        print(f"Información externa de {len(ts)} acciones...")
        noticias(ts, univ["nombres"], _ruta(carpeta_estado, "noticias.csv"))
        analistas(ts, _ruta(carpeta_estado, "analistas.csv"), hoy)
        resultados(ts, _ruta(carpeta_estado, "resultados.csv"))
        cambios_analistas(ts, _ruta(carpeta_estado, "cambios_analistas.csv"))
        trump(_ruta(carpeta_estado, "trump.csv"), univ["nombres"])
    except Exception as e:
        print(f"  aviso: fallo en la información externa: {e}")
    print(f"  información externa en {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
class Senales:
    """Lee los registros y da, para una acción y una fecha, las señales externas de los días anteriores."""

    def __init__(self, carpeta_estado, sectores):
        self.sectores = sectores

        def leer(n):
            r = _ruta(carpeta_estado, n)
            return pd.read_csv(r, dtype=str) if os.path.exists(r) else pd.DataFrame()
        self.noticias = leer("noticias.csv")
        if len(self.noticias):
            self.noticias["f"] = pd.to_datetime(self.noticias.fecha, utc=True, errors="coerce").dt.tz_localize(None)
            self.noticias["tono"] = pd.to_numeric(self.noticias.tono, errors="coerce")
        self.trump = leer("trump.csv")
        if len(self.trump):
            self.trump["f"] = pd.to_datetime(self.trump.fecha, errors="coerce")
            self.trump["tono"] = pd.to_numeric(self.trump.tono, errors="coerce")
        self.res = leer("resultados.csv")
        if len(self.res):
            self.res["f"] = pd.to_datetime(self.res.fecha, errors="coerce")
            self.res["sorpresa_pct"] = pd.to_numeric(self.res.sorpresa_pct, errors="coerce")
        self.ana = leer("analistas.csv")
        self.cam = leer("cambios_analistas.csv")
        if len(self.cam):
            self.cam["f"] = pd.to_datetime(self.cam.fecha, errors="coerce")
            self.cam["v"] = self.cam.accion.map({"up": 1, "down": -1}).fillna(0)
        if len(self.res):
            est = pd.to_numeric(self.res.eps_estimado, errors="coerce")
            real = pd.to_numeric(self.res.eps_real, errors="coerce")
            self.res["sorpresa"] = (real - est) / est.abs().where(est.abs() > 1e-9)

    def sorpresa(self, t, d, dias=91):
        """Última sorpresa de resultados (fracción) de los últimos `dias` días, como en el backtest."""
        if not len(self.res):
            return None
        x = self.res[(self.res.ticker == t) & (self.res.f < d) & (self.res.f > d - pd.Timedelta(days=dias))
                     & self.res.sorpresa.notna()]
        return float(x.sort_values("f").sorpresa.iloc[-1]) if len(x) else None

    def cambios_netos(self, t, d, dias=30):
        """Subidas menos bajadas de recomendación de los últimos `dias` días."""
        if not len(self.cam):
            return 0
        x = self.cam[(self.cam.ticker == t) & (self.cam.f < d) & (self.cam.f >= d - pd.Timedelta(days=dias))]
        return int(x.v.sum())

    def de(self, t, d, dias=5):
        cfg = config.EXTERNOS
        d0 = d - pd.Timedelta(days=dias)
        s = dict(tono_noticias=None, n_noticias=0, trump=0.0, trump_textos=[], sorpresa=None, potencial=None)
        if len(self.noticias):
            x = self.noticias[(self.noticias.ticker == t) & (self.noticias.f > d0) &
                              (self.noticias.f <= d + pd.Timedelta(days=1))]
            if len(x):
                s["tono_noticias"], s["n_noticias"] = float(x.tono.mean()), len(x)
        if len(self.trump):
            pais = t.rsplit(".", 1)[1] if "." in t else "US"
            pais = {"T": "JP", "KS": "KR", "NS": "IN", "AX": "AU", "TO": "CA", "L": "GB", "DE": "DE", "PA": "FR",
                    "SW": "CH", "MC": "ES", "MI": "IT"}.get(pais, pais)
            sec = self.sectores.get(t, "")
            x = self.trump[(self.trump.f > d0) & (self.trump.f <= d + pd.Timedelta(days=1))]
            for _, r in x.iterrows():
                # solo cuenta lo que puede mover la acción: que la nombre, o aranceles/sanciones que tocan su país
                # o su sector (los posts sobre la Fed o de política no cuentan para los bancos)
                paises = str(r.paises if r.paises == r.paises else "").split()
                aranceles = int(float(r.aranceles or 0))
                # (que la nombre se apunta para el informe, pero no bloquea: FinBERT lee mal el tono de sus posts,
                # p. ej. un post a favor de Nvidia que habla de "damage" sale negativo)
                if t in str(r.empresas).split():
                    s["trump_textos"].append(str(r.texto)[:120])
                toca = (aranceles and pais in paises) \
                    or (aranceles and sec and sec in str(r.sectores).split("|") and (not paises or pais in paises))
                if toca and r.tono == r.tono:
                    s["trump"] += float(r.tono)
                    s["trump_textos"].append(str(r.texto)[:120])
        if len(self.res):
            x = self.res[(self.res.ticker == t) & (self.res.f <= d) & self.res.sorpresa_pct.notna() &
                         (self.res.f > d - pd.Timedelta(days=cfg["dias_resultados"]))]
            if len(x):
                s["sorpresa"] = float(x.sort_values("f").sorpresa_pct.iloc[-1])
        if len(self.ana):
            x = self.ana[self.ana.ticker == t]
            if len(x):
                r = x.iloc[-1]
                try:
                    s["potencial"] = 100 * (float(r.objetivo_medio) / float(r.precio) - 1)
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
        return s

    def descarta(self, t, d):
        """Motivo para no comprar t, o None."""
        cfg = config.EXTERNOS
        s = self.de(t, d)
        if s["n_noticias"] >= cfg["min_noticias"] and s["tono_noticias"] is not None \
                and s["tono_noticias"] < cfg["tono_min"]:
            return f"noticias negativas ({s['tono_noticias']:+.2f}, {s['n_noticias']})"
        if s["trump"] < cfg["trump_min"]:
            return f"Trump en contra ({s['trump']:+.2f})"
        if s["sorpresa"] is not None and s["sorpresa"] < 0:
            return f"resultados por debajo de lo esperado ({s['sorpresa']:+.1f} %)"
        return None


def html_senales(carpeta_estado, estados, sectores, nombres):
    """Tabla con las señales externas de las posiciones de las estrategias amplias y los últimos posts de Trump."""
    try:
        sen = Senales(carpeta_estado, sectores)
    except Exception as e:
        return f"<p>Información externa no disponible: {html.escape(str(e))}</p>"
    d = pd.Timestamp(dt.date.today())
    filas = []
    for n, est in sorted(estados.items()):
        if "amplio" not in n and "externa" not in n:
            continue
        for t in sorted(est.get("posiciones", {})):
            s = sen.de(t, d)
            f = lambda v, fmt: "" if v is None else format(v, fmt)  # noqa: E731
            filas.append(f"<tr><td>{n}</td><td>{t}</td><td>{html.escape(str(nombres.get(t, '')))}</td>"
                         f"<td>{f(s['tono_noticias'], '+.2f')}</td><td>{s['n_noticias']}</td>"
                         f"<td>{f(s['trump'] or None, '+.2f')}</td><td>{f(s['sorpresa'], '+.1f')}</td>"
                         f"<td>{f(s['potencial'], '+.0f')}</td></tr>")
    out = ["<h2>Información externa de las posiciones</h2>",
           "<p>Tono de noticias y de posts de Trump de los últimos 5 días (FinBERT, de -1 a +1); última sorpresa de "
           "resultados (%) y potencial hasta el precio objetivo medio de los analistas (%).</p>",
           "<table><tr><th>Estrategia</th><th>Ticker</th><th>Nombre</th><th>Noticias</th><th>N</th><th>Trump</th>"
           "<th>Sorpresa</th><th>Potencial</th></tr>" + "".join(filas) + "</table>"]
    if len(sen.trump):
        x = sen.trump[(sen.trump.paises.fillna("") != "") | (sen.trump.sectores.fillna("") != "") |
                      (sen.trump.empresas.fillna("") != "")].sort_values("f").tail(15)
        out.append("<h3>Últimos posts de Trump que tocan países, sectores o empresas</h3><table>"
                   "<tr><th>Fecha</th><th>Tono</th><th>Países</th><th>Sectores</th><th>Empresas</th><th>Texto</th></tr>")
        for _, r in x.iloc[::-1].iterrows():
            out.append(f"<tr><td>{r.fecha}</td><td>{r.tono}</td><td>{r.paises}</td><td>{r.sectores}</td>"
                       f"<td>{r.empresas}</td><td>{html.escape(str(r.texto)[:200])}</td></tr>")
        out.append("</table>")
    return "\n".join(out)
