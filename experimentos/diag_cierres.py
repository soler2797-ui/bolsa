import sys,os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from bolsa import datos
from bolsa import universos,control
import config
pd.set_option("display.width",220)
u=universos.cargar(refrescar_pequenas=False)
refs=[v[0] for v in config.REFERENCIAS.values()]
ts=sorted(set(u["amplio"])|set(u["pequenas"])|set(u["grandes"])|set(refs))
c=datos.descargar(ts,"2026-11-02",usar_cache=False)
for t in refs+["ASML.AS","SAP.DE","0AAR.IL"]:
    print(t); print(pd.DataFrame({k:c[k][t] for k in("open","high","low","close","volume")}).tail(11).to_string())
C,L,H=c["close"],c["low"],c["high"]
fuera=((C<L*0.998)|(C>H*1.002))
print("cierres fuera de [mínimo, máximo] por día y región"); print(fuera.T.groupby(control.region).sum().T.tail(16).to_string())
rep=(C.diff()==0)&(L!=H); print("cierre repetido con el día movido"); print(rep.T.groupby(control.region).sum().T.tail(16).to_string())
g=[t for t in u["grandes"] if t in C]; print("en grandes:",{t:int(fuera[t].sum()) for t in g if fuera[t].sum()>1})
a=[t for t in u["amplio"] if t in C]; x=fuera[a].sum(); print("amplio con >2 días:",x[x>2].sort_values(ascending=False).head(40).to_dict(), (x>2).sum())
p=[t for t in u["pequenas"] if t in C]; x=fuera[p].sum(); print("pequeñas con >2 días:",x[x>2].sort_values(ascending=False).head(40).to_dict(), (x>2).sum())
print("ceros:",{k:int((c[k]==0).sum().sum()) for k in("open","high","low","close")})
