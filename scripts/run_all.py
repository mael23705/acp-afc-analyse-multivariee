"""Exécute toute l'analyse : tableaux dans results/, figures dans figures/."""
import runpy
from pathlib import Path

here = Path(__file__).resolve().parent
for script in ["01_acp.py", "02_afc.py", "03_extension_acp.py", "04_extension_afc.py"]:
    print(f"\n=== {script} ===")
    runpy.run_path(str(here / script), run_name="__main__")
