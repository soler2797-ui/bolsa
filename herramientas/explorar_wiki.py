"""Descarga el wikitext de páginas de Wikipedia (actual y en fechas pasadas) para estudiar las fuentes."""
import gzip, json, os, sys, time, urllib.parse, urllib.request

UA = {"User-Agent": "bolsa-simulador/1.0 (github.com/soler2797-ui/bolsa)"}
SAL = "explorar2"

def rev(lang, title, fecha=None):
    q = dict(action="query", prop="revisions", titles=title, rvlimit=1, rvprop="timestamp|ids|content",
             rvslots="main", format="json", formatversion=2, redirects=1)
    if fecha:
        q.update(rvdir="older", rvstart=fecha + "T00:00:00Z")
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(q)
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                j = json.load(r)
            p = j["query"]["pages"][0]
            if "revisions" not in p:
                return None, None
            rv = p["revisions"][0]
            return rv["timestamp"], rv["slots"]["main"]["content"]
        except Exception as e:
            print("  error", lang, title, fecha, e); time.sleep(3 * (i + 1))
    return None, None

def main():
    paginas = [l.split("|") for l in open("herramientas/paginas.txt", encoding="utf-8").read().split("\n") if l.strip()]
    fechas = [None] + [f"{a}-{m:02d}-01" for a in range(2014, 2027) for m in (1, 4, 7, 10)]
    os.makedirs(SAL, exist_ok=True)
    resumen = []
    for lang, title in paginas:
        vistos = set()
        for f in fechas:
            ts, txt = rev(lang, title, f)
            if ts in vistos:
                resumen.append(f"{lang}|{title}|{f}|{ts}|igual"); continue
            vistos.add(ts)
            n = f"{lang}_{title.replace('/', '_')}_{f or 'actual'}.txt.gz"
            if txt:
                with gzip.open(os.path.join(SAL, n), "wt", encoding="utf-8") as g:
                    g.write(txt)
            resumen.append(f"{lang}|{title}|{f}|{ts}|{len(txt or '')}")
            time.sleep(0.2)
    open(os.path.join(SAL, "resumen.txt"), "w", encoding="utf-8").write("\n".join(resumen))

main()
