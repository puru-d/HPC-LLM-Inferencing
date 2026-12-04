#!/usr/bin/env python3
"""Package code and measured evidence without weights, runtimes or course PDFs."""
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = ROOT / 'output/HPC_LLM_Inference_Report.pdf'
    audit = ROOT / 'output/audit.json'
    if not report.exists() or not audit.exists():
        raise SystemExit('Generate and review the report first.')
    checks = json.loads(audit.read_text())
    if checks['errors']:
        raise SystemExit('Measurement audit failed.')
    latest = ROOT / 'experiments/latest.json'
    if latest.exists():
        run_dir = ROOT / json.loads(latest.read_text())['run_directory']
        run = json.loads((run_dir / 'run.json').read_text())
        stepwise_audit = ROOT / 'output/stepwise' / run['run_id'] / 'audit.json'
        if run['status'] != 'complete' or not stepwise_audit.exists():
            raise SystemExit('Finish and analyse the latest stepwise run before packaging it.')
        if json.loads(stepwise_audit.read_text())['errors']:
            raise SystemExit('Stepwise audit failed.')
    target = ROOT / 'output/HPC_LLM_Study_Submission.zip'
    roots = ['scripts', 'tests', 'docs', 'licenses', 'data', 'results', 'logs',
             'output/figures', 'experiments', 'output/stepwise']
    files = [ROOT / name for name in ['README.md', 'requirements-analysis.txt',
                                      'requirements-analysis-lock.txt', '.gitignore']]
    for directory in roots:
        path = ROOT / directory
        if path.exists():
            files.extend(p for p in path.rglob('*') if p.is_file()
                         and p.name != '.DS_Store' and '__pycache__' not in p.parts
                         and p.suffix not in ['.pyc', '.gguf', '.zip', '.tmp'])
    files.extend(ROOT / 'output' / name for name in ['HPC_LLM_Inference_Report.pdf',
                 'summary.csv', 'runs.csv', 'requests.csv', 'summary.json', 'audit.json',
                 'capacity_validation.json'])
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
