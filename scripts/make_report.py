"""Build LaTeX tables and figures from results/*.csv.

  python scripts/make_report.py            # reads results/, writes results/tables, results/figures
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcp import report  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    res = Path(a.results)
    print("tables :", [p.name for p in report.build_tables(res, res / "tables")])
    print("figures:", report.build_figures(res, res / "figures"))
