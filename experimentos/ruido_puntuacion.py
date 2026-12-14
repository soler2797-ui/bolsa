"""ruido.py para puntuacion."""
import os, sys
os.environ["RUIDO"] = "puntuacion"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ruido
if __name__ == "__main__":
    ruido.main(sys.argv[1])
