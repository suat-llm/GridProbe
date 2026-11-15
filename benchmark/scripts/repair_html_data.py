"""Create the isolated prospective HTML-v0.6 revision; does not activate or run it."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.html_dataset_repair import build_draft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft-root', type=Path, default=ROOT/'revisions/html-v06-draft')
    args = parser.parse_args()
    result = build_draft(ROOT, args.draft_root)
    print(json.dumps({k:v for k,v in result.items() if k!='tasks'}, ensure_ascii=False, indent=2))
    return 0 if result['status']=='DRAFT_COMPLETE_NOT_ACTIVATED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
