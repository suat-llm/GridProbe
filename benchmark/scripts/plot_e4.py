#!/usr/bin/env python3
"""E4 manual figures from the reports/ CSVs only (no rescoring, no inference).

Usage: python scripts/plot_e4.py REPORT_DIR [--out DIR] [--source mock|real] [--model-role MODEL=pure_text]
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.manual_plots import plot_main

if __name__=='__main__':sys.exit(plot_main('E4'))
