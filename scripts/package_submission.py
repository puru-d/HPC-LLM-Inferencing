#!/usr/bin/env python3
"""Validate and package the single final report, code and measured evidence."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest_path = ROOT / 'experiments/submission.json'
    if not manifest_path.exists():
        raise SystemExit('Build the final report with scripts/build_report.py first.')
    manifest = json.loads(manifest_path.read_text())
    report = ROOT / manifest['report']
    evidence = json.loads((ROOT / manifest['evidence']).read_text())
    if not report.exists() or hashlib.sha256(report.read_bytes()).hexdigest() != evidence['report_sha256']:
        raise SystemExit('Final report is missing or differs from its recorded evidence. Rebuild it.')
    for key in ['main_run', 'slot_run']:
        run_dir = ROOT / manifest[key]
        run = json.loads((run_dir / 'run.json').read_text())
        audit_path = ROOT / 'output/stepwise' / run['run_id'] / 'audit.json'
        if run['status'] != 'complete' or not audit_path.exists():
            raise SystemExit('Finish and analyse both measured runs before packaging.')
        if json.loads(audit_path.read_text())['errors']:
            raise SystemExit('Measurement audit failed: ' + run['run_id'])
    published_pdfs = sorted((ROOT / 'output').rglob('*.pdf'))
    if published_pdfs != [report]:
        raise SystemExit('Expected exactly one final PDF under output/. Archive redundant reports first.')
    target = ROOT / 'output/HPC_LLM_Study_Submission.zip'
    roots = ['scripts', 'tests', 'docs', 'licenses', 'data', 'experiments', 'output/stepwise', 'output/pdf']
    files = [ROOT / name for name in ['README.md', 'requirements-analysis.txt',
                                      'requirements-analysis-lock.txt', '.gitignore']]
    for directory in roots:
        files.extend(p for p in (ROOT / directory).rglob('*') if p.is_file()
                     and p.name not in ['.DS_Store', 'verified_models.json']
                     and '__pycache__' not in p.parts
                     and p.suffix not in ['.pyc', '.gguf', '.zip', '.tmp'])
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(set(files)):
            archive.write(p, 'HPC_LLM_Study/' + str(p.relative_to(ROOT)))
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError('ZIP integrity error: ' + bad)
        print('%s: %d files, %.1f MiB' % (target, len(archive.namelist()), target.stat().st_size / 2**20))


if __name__ == '__main__':
    main()
