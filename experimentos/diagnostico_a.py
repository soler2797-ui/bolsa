import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagnostico_datos
if __name__ == "__main__":
    diagnostico_datos.main(sys.argv[1])
