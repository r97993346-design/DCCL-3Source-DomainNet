"""Private dependency path for the official PEGO reproduction."""
import sys
from pathlib import Path
CODE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(CODE),str(CODE/'reproduction/deps')]
