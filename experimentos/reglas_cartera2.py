"""Repetición de reglas_cartera con las reglas de curva corregidas (miran una cartera sombra).
Reglas: curva_ma100, curva_ma100_vende, freno_dd20, correlacion, vol_objetivo (mismo protocolo)."""
import os, sys
os.environ["REGLAS"] = "curva_ma100,curva_ma100_vende,freno_dd20,correlacion,vol_objetivo"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reglas_cartera
if __name__ == "__main__":
    reglas_cartera.main(sys.argv[1])
