#!/usr/bin/env python3
"""Run a matched 1/2/4-slot follow-up using the Windows study's saved runner."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys

from stepwise import slot_sweep_trials

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('main_run', type=Path)
    args = parser.parse_args()
    source = (ROOT / args.main_run).resolve()
    main_run = json.loads((source / 'run.json').read_text(encoding='utf-8'))
    protocol = dict(main_run['protocol'])
    if (sys.platform != 'win32' or main_run['status'] != 'complete'
            or protocol.get('backend') != 'Intel CPU + Vulkan' or protocol.get('gpu_layers') != 14):
        parser.error('Expected Windows and a completed Intel hybrid source run')

    provenance = source / 'provenance'
    sys.path.insert(0, str(provenance))
    # The active modules are already loaded to get the declared sweep sequence.
    # Load the archived versions together so stepwise imports its matching study.
    del sys.modules['study']
    del sys.modules['stepwise']
    import stepwise as archived

    lab = archived.lab
    archived.ROOT = lab.ROOT = ROOT
    lab.ENGINE = ROOT / 'vendor/llama-b12893-win-vulkan'
    lab.SERVER = lab.ENGINE / 'llama-server.exe'
    lab.FILES = {name: ROOT / 'models' / path.name for name, path in lab.FILES.items()}
    if archived.FIXED != protocol['fixed']:
        raise ValueError('Archived runner does not match the original fixed settings')
    for filename, field in [('workloads.json', 'workloads_sha256'), ('quality_tasks.json', 'quality_tasks_sha256')]:
        expected = protocol[field]
        if any(hashlib.sha256(archived.dataset_bytes(path)).hexdigest() != expected
               for path in [provenance / filename, ROOT / 'data' / filename]):
            raise ValueError(f'Dataset hash mismatch for {filename}')
    archived.WORKLOADS = json.loads((provenance / 'workloads.json').read_bytes())['workloads']
    model = lab.FILES['q4_k_m']
    if archived.digest(model) != main_run['model_manifest'][model.name]['sha256']:
        raise ValueError('Q4_K_M weight hash differs from the original Windows run')

    run_id = dt.datetime.now(archived.IST).strftime('win-slots-%Y%m%d-%H%M%S')
    run_dir = ROOT / 'experiments/runs' / run_id
    run_dir.mkdir(parents=True)
    lab.hardware(run_dir / 'hardware.json')
    hardware = json.loads((run_dir / 'hardware.json').read_text(encoding='utf-8'))
    if 'i7-1355U' not in hardware['cpu'] or 'Iris(R) Xe' not in hardware['gpu']['description']:
        raise ValueError('Expected Intel Core i7-1355U and Iris Xe')
    protocol.update(slot_sweep=True, slot_sequence=[1, 2, 4], clients=4,
                    created_at=archived.now(), machine=hardware['platform'])
    archived.write(run_dir / 'protocol.json', protocol)
    shutil.copytree(provenance, run_dir / 'provenance', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__, run_dir / 'provenance')
    manifest = {'run_id': run_id, 'status': 'running', 'started_at': archived.now(),
                'requested_experiments': 'batching', 'protocol': protocol, 'experiments': [],
                'model_manifest': main_run['model_manifest'],
                'source_run_id': main_run['run_id']}
    archived.write(run_dir / 'run.json', manifest)
    print('RUN DIRECTORY:', run_dir, flush=True)
    name = 'batching'
    exp = archived.EXPERIMENTS[name]
    directory = run_dir / exp['id']
    baseline = {'precision': 'q4_k_m', 'slots': 1, 'cache_prompt': False}
    objective = 'Equal-weight geometric mean of output-throughput ratios with no loss on the fixed sanity suite.'
    archived.write(directory / 'experiment.json', dict(exp, name=name, baseline_config=baseline,
                   selection_objective=objective, declared_before_baseline=archived.now()))
    try:
        stages = []
        for stage_id, config, hypothesis in slot_sweep_trials(baseline):
            previous = stages[-1] if stages else None
            stages.append(archived.run_stage(run_dir, name, stage_id, config, protocol, hypothesis, previous=previous))
        selected, scores = archived.select(stages, exp['workloads'])
        decision = {'selected_stage': selected['stage_id'], 'selected_config': selected['config'],
                    'reason': objective, 'scores': scores, 'written_at': archived.now(),
                    'next_step': 'Report throughput, waiting and streaming tradeoffs.'}
        archived.write(directory / 'decision.json', decision)
        recheck = archived.run_stage(run_dir, name, 'reference_recheck', baseline, protocol,
                                     'Repeat the one-slot reference to measure time-dependent drift.', recheck=True)
        manifest['experiments'].append({'name': name, 'stages': stages, 'decision': decision,
                                        'reference_recheck': recheck})
        manifest.update(status='complete', completed_at=archived.now())
    except BaseException as exc:
        manifest.update(status='failed', error=str(exc), failed_at=archived.now())
        raise
    finally:
        archived.write(run_dir / 'run.json', manifest)
    print('COMPLETE:', run_dir, flush=True)


if __name__ == '__main__':
    main()
