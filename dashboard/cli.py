import sys
import os
from streamlit.web import cli as stcli

def main():
    # Trova il percorso assoluto di app.py nel pacchetto installato
    package_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(package_dir, "app.py")
    
    # Simula il comando "streamlit run ..."
    sys.argv = ["streamlit", "run", app_path] + sys.argv[1:]
    
    # Lancia Streamlit
    sys.exit(stcli.main())