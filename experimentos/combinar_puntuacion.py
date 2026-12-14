"""combinar.py para puntuacion (ver la cabecera de combinar.py)."""
import os, sys
os.environ["COMBINAR"] = "puntuacion"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combinar
if __name__ == "__main__":
    combinar.main(sys.argv[1])
