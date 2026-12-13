"""Descarga el wikitext de páginas de Wikipedia: la versión actual y la vigente al principio de cada trimestre.

Pide primero la lista de revisiones (sin texto) y después el texto de las elegidas en lotes de 50.
"""
import gzip, json, os, sys, time, urllib.parse, urllib.request
import pandas as pd

UA = {"User-Agent": "bolsa-simulador/1.0 (https://github.com/soler2797-ui/bolsa)"}
SAL = sys.argv[1] if len(sys.argv) > 1 else "explorar2"


def api(lang, **q):
    q.update(action="query", format="json", formatversion=2)
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(q)
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print("  error", lang, q.get("titles") or q.get("revids", "")[:30], e, flush=True)
            time.sleep(5 * (i + 1))
    return None


def revisiones(lang, title):
    """Todas las revisiones (id, fecha) desde 2013."""
    res, cont = [], {}
    while True:
        j = api(lang, prop="revisions", titles=title, redirects=1, rvprop="ids|timestamp", rvlimit=500,
                rvend="2013-01-01T00:00:00Z", **cont)
        if not j:
            break
        p = j["query"]["pages"][0]
        res += [(r["revid"], r["timestamp"]) for r in p.get("revisions", [])]
        if "continue" not in j:
            break
        cont = {"rvcontinue": j["continue"]["rvcontinue"]}
    return res


def textos(lang, ids):
    out = {}
    for i in range(0, len(ids), 50):
        j = api(lang, prop="revisions", revids="|".join(map(str, ids[i:i + 50])), rvprop="ids|timestamp|content",
                rvslots="main")
        if not j:
            continue
        for p in j["query"]["pages"]:
            for r in p.get("revisions", []):
                out[r["revid"]] = (r["timestamp"], r["slots"]["main"].get("content", ""))
    return out


def main():
    paginas = [l.split("|") for l in open("herramientas/paginas.txt", encoding="utf-8").read().split("\n") if l.strip()]
    fechas = [pd.Timestamp(f"{a}-{m:02d}-01", tz="UTC") for a in range(2014, 2027) for m in (1, 4, 7, 10)]
    os.makedirs(SAL, exist_ok=True)
    resumen = []
    for lang, title in paginas:
        revs = revisiones(lang, title)
        print(lang, title, len(revs), flush=True)
        if not revs:
            resumen.append(f"{lang}|{title}|sin revisiones")
            continue
        revs = sorted((pd.Timestamp(ts), rid) for rid, ts in revs)
        elegidas = {}
        for f in fechas + [pd.Timestamp.now(tz="UTC")]:
            antes = [r for r in revs if r[0] <= f]
            if antes:
                elegidas.setdefault(antes[-1][1], []).append(f)
        txt = textos(lang, list(elegidas))
        filas = []
        for rid, fs in elegidas.items():
            if rid not in txt:
                continue
            ts, contenido = txt[rid]
            n = f"{lang}_{title.replace('/', '_')}_{rid}.txt.gz"
            with gzip.open(os.path.join(SAL, n), "wt", encoding="utf-8") as g:
                g.write(contenido)
            for f in fs:
                filas.append(f"{lang}|{title}|{f.date()}|{ts}|{rid}|{n}|{len(contenido)}")
        resumen += sorted(filas)
    open(os.path.join(SAL, "resumen.txt"), "w", encoding="utf-8").write("\n".join(resumen))


main()
