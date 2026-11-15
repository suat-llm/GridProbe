#!/usr/bin/env python3
"""Assemble the SokoState-Bench v0.6 release folder (dataset, skins, generator, results, reports) from frozen files only,
write per-file SHA-256 checksums and a .tar.gz next to it. Copies; never moves or edits a source file.
Usage: build_release.py [--out ../release/SokoState-Bench-v0.6]
"""
import argparse, hashlib, json, shutil, tarfile
from pathlib import Path
V07 = Path(__file__).resolve().parents[1]; V06 = V07.parent


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    (shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '.DS_Store')) if src.is_dir() else shutil.copy2(src, dst))


def main():
    a = argparse.ArgumentParser(); a.add_argument('--out', default=str(V06 / 'release/SokoState-Bench-v0.6')); out = Path(a.parse_args().out)
    if out.exists(): raise SystemExit('RELEASE_EXISTS: ' + str(out))
    d = out / 'dataset'
    for t in ('E0', 'E12', 'E3', 'E4'):
        copy(V06 / f'data/public/{t}.jsonl', d / f'public/{t}.jsonl')
        for kind in ('answers', 'index'): copy(V06 / f'data/private/{t}-{kind}.jsonl', d / f'answers/{t}-{kind}.jsonl')
        copy(V06 / f'data/private/boards/{t}.jsonl', d / f'levels/{t}.jsonl')
    copy(V06 / 'data/public/images', d / 'public/images')
    copy(V06 / 'skins', out / 'skins')
    copy(V06 / 'shared', out / 'generator')
    for f in ('manifests/input-freeze-003.json', 'manifests/code-build-scope-010.json', 'manifests/code-build-scope-011.json'):
        copy(V06 / f, out / 'freeze' / Path(f).name)
    copy(V06 / 'freezes/v0.6-final-20261020/FREEZE.md', out / 'freeze/FREEZE-v0.6-final.md')
    r = out / 'results'
    for f in ('SUMMARY-20261019.md', 'final-tables.md', 'final-tables.json', 'results.html'):
        copy(V06 / 'reports/final' / f, r / f)
    keep = ('per-item.csv', 'metrics.json', 'report.md', 'stability.json')
    for t in ('E0', 'E12', 'E3', 'E4'):
        for run in sorted((V06 / 'reports/final' / t / 'runs').glob('*')):
            if not (run / 'metrics.json').exists(): continue
            import csv; csv.field_size_limit(10 ** 9)
            with open(run / 'per-item.csv', encoding='utf-8-sig') as fh: model = next(csv.DictReader(fh))['model_id'].replace('/', '--').replace(':', '@')
            for f in list(keep) + [p.name for p in run.glob('*.svg')]:
                if (run / f).exists(): copy(run / f, r / 'per-model' / t / model / f)
        if (V06 / 'reports/final' / t / 'models').exists(): copy(V06 / 'reports/final' / t / 'models', r / 'cross-model' / t)
    for f in ('v07-closed-full-set.md', 'v07-closed-full-set.json', 'robustness/e0-lenient-parse.csv', 'verification/coverage.json'):
        if (V07 / 'reports' / f).exists(): copy(V07 / 'reports' / f, r / 'v07' / f)
    for f in ('docs', 'references/html-v06-manual.txt'):
        copy(V06 / f, out / 'protocol' / Path(f).name)
    report = V07 / 'reports/REPORT.md'
    if report.exists(): copy(report, out / 'REPORT.md')
    readme = V07 / 'reports/RELEASE-README.md'
    if readme.exists(): copy(readme, out / 'README.md')
    files = sorted(p for p in out.rglob('*') if p.is_file())
    with open(out / 'CHECKSUMS.sha256', 'w') as fh:
        for p in files: fh.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n')
    archive = out.parent / (out.name + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as tf: tf.add(out, arcname=out.name)
    print(json.dumps(dict(folder=str(out), files=len(files) + 1, archive=str(archive), archive_mb=round(archive.stat().st_size / 2**20, 1))))


if __name__ == '__main__':
    main()
