"""Run the complete fixed analysis from any working directory."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(root/'src'/'bridge_analysis.py'),*sys.argv[1:]],check=True)
