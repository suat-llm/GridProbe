"""Original v0.6 entry point, redirected to the integrated frozen public/private builder.
Formal parameters and output root are fixed by implementation-spec.md.
"""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.dataset import build

def main():
 parser=argparse.ArgumentParser(description='Build the fixed integrated E12 dataset')
 parser.parse_args()
 result=build(['E12']);print(json.dumps(result,ensure_ascii=False,indent=2))
 return 0 if all(x.get('state') in ('COMPLETE','EXISTING') or x.get('passed') for x in result.values()) else 1
if __name__=='__main__':raise SystemExit(main())
