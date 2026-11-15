#!/usr/bin/env python3
"""E1 manual figures from the reports/ CSVs only (no rescoring, no inference).

Usage: python scripts/plot_e1.py REPORT_DIR [--out DIR] [--source mock|real]
E1 and E2 share one E12 report directory (reports/<source>/E12); this writes the E1 figures and manual-charts-e1.html.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.manual_plots import plot_main

if __name__=='__main__':sys.exit(plot_main('E1'))
