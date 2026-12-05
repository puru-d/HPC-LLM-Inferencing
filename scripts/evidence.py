"""Validate saved measurements and recompute summaries without running inference."""
import datetime
import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
import statistics

from stepwise import audit_cell, summarise, EXPERIMENTS, require_one_change


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(path):
    """Keep source/provenance hashes stable under Windows CRLF checkouts."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def amdahl(prompt, decode, acceleration):
    if prompt <= 0 or decode <= 0 or acceleration < 1:
        raise ValueError('Positive phase durations and acceleration >= 1 required')
    return (prompt + decode) / (prompt + decode / acceleration)


def close(a, b, label):
    if not (math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7)):
        raise ValueError('Saved metric differs from raw evidence: ' + label)


def stage_directory(root, stage):
    value = PureWindowsPath(stage['directory'])
    path = root.joinpath(*value.parts).resolve()
    if value.is_absolute() or root.resolve() not in path.parents:
        raise ValueError('Stage evidence must be inside the repository')
    return path


def audit_run_data(run_dir, run, root):
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    if run['status'] != 'complete':
        raise ValueError('Run is incomplete: ' + run['run_id'])
    protocol = run['protocol']
    if (protocol['repeats'], protocol['requests'], protocol['output_tokens']) != (3, 12, 64):
        raise ValueError('Expected three repeats, twelve requests and sixty-four output tokens')
    for name, field in [('workloads.json', 'workloads_sha256'), ('quality_tasks.json', 'quality_tasks_sha256')]:
        data = (run_dir / 'provenance' / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(data).hexdigest() != protocol[field] or json.loads(data) != load(root / 'data' / name):
            raise ValueError('Dataset differs from its declared hash or shared inputs: ' + name)
    if run['model_manifest'] != load(root / 'data/model_manifest.json'):
        raise ValueError('Model manifest differs between runs')
    dataset = load(run_dir / 'provenance/workloads.json')['workloads']
    tasks = load(run_dir / 'provenance/quality_tasks.json')
    counts = {'primary_requests': 0, 'reference_recheck_requests': 0, 'profile_requests_excluded': 0}
    sources = []
    windows = protocol.get('backend') == 'Intel CPU + Vulkan'
    layers = protocol.get('gpu_layers', 29)
    for exp in run['experiments']:
        change = EXPERIMENTS[exp['name']]['change']
        for before, after in zip(exp['stages'], exp['stages'][1:]):
            require_one_change(before['config'], after['config'], change)
        for stage in exp['stages'] + [exp['reference_recheck']]:
            directory = stage_directory(root, stage)
            if run_dir not in directory.parents:
                raise ValueError('Stage evidence belongs to a different run')
            primary = stage in exp['stages']
            declaration = stage['hypothesis']
            repeats = 3 if primary else 1
            if declaration['repeats'] != repeats:
                raise ValueError('Stage repetition declaration changed')
            files = sorted((directory / 'results').glob('*.json'))
            if len(files) != repeats * len(EXPERIMENTS[exp['name']]['workloads']):
                raise ValueError('Missing result cells: ' + str(directory))
            cells = []
            for path in files:
                cell = load(path)
                audit_cell(cell)
                slots = stage['config']['slots']
                if (cell['cache_prompt'] != stage['config']['cache_prompt']
                        or cell['concurrency'] != EXPERIMENTS[exp['name']]['clients']
                        or cell['n_requests'] != 12 or cell['n_predict'] != 64
                        or cell['input_tokens'] != len(dataset[cell['workload']][0])
                        or len(cell['slots_before']) != slots
                        or any(s['n_ctx'] != protocol['fixed']['context_tokens'] // slots for s in cell['slots_before'])):
                    raise ValueError('Workload or serving controls changed in ' + str(path))
                args = cell['server']['args']
                model = PureWindowsPath(args[args.index('-m') + 1]).name
                if model != 'qwen2.5-1.5b-instruct-' + stage['config']['precision'] + '.gguf':
                    raise ValueError('Effective model differs from the precision declaration')
                controls = {'-t': protocol['fixed']['cpu_threads'], '-tb': protocol['fixed']['cpu_threads'],
                            '-np': slots, '-c': protocol['fixed']['context_tokens'],
                            '-b': protocol['fixed']['batch_tokens'], '-ub': protocol['fixed']['microbatch_tokens'],
                            '-ctk': protocol['fixed']['kv_precision'], '-ctv': protocol['fixed']['kv_precision'],
                            '--flash-attn': 'on', '--cache-ram': 0, '-ngl': layers if windows else 99}
                if any(str(args[args.index(k) + 1]) != str(v) for k, v in controls.items()):
                    raise ValueError('Effective engine flags differ from the protocol')
                if datetime.datetime.fromisoformat(declaration['written_at']) > datetime.datetime.fromisoformat(cell['measurement_call_started_at']):
                    raise ValueError('Hypothesis follows its measurement')
                rows, summary = cell['requests'], cell['summary']
                calculated = {'output_tps': sum(r['output_tokens'] for r in rows) / summary['wall_s'],
                              'ttft_median_ms': 1000 * statistics.median(r['ttft_s'] for r in rows),
                              'tpot_median_ms': 1000 * statistics.median(r['tpot_s'] for r in rows),
                              'latency_median_ms': 1000 * statistics.median(r['latency_s'] for r in rows)}
                for key, value in calculated.items():
                    close(summary[key], value, str(path) + ':' + key)
                for row in rows:
                    offsets = row['token_offsets_s']
                    if len(offsets) != 64 or offsets != sorted(offsets) or row['final']['timings']['predicted_n'] != 64:
                        raise ValueError('Token timing/count mismatch')
                    close(row['ttft_s'], offsets[0], 'TTFT offsets')
                    close(row['tpot_s'], (offsets[-1] - offsets[0]) / 63, 'TPOT offsets')
                counts['primary_requests' if primary else 'reference_recheck_requests'] += len(rows)
                sources.append(str(path.relative_to(root)))
                cells.append(cell)
            for workload in EXPERIMENTS[exp['name']]['workloads']:
                if sorted(c['repeat'] for c in cells if c['workload'] == workload) != list(range(1, repeats + 1)):
                    raise ValueError('Missing or duplicated workload repetitions')
            recomputed = summarise(cells)
            for workload, summary in recomputed.items():
                for metric in ['output_tps', 'ttft_median_ms', 'tpot_median_ms', 'latency_median_ms',
                               'engine_prompt_mean_ms', 'engine_decode_mean_ms', 'mean_reused_prompt_tokens']:
                    close(stage['workloads'][workload][metric], summary[metric], stage['stage_id'] + ':' + metric)
                for metric in ['output_tps', 'ttft_median_ms', 'tpot_median_ms']:
                    close(stage['workloads'][workload][metric + '_sd'], summary[metric + '_sd'], 'Repeat SD')
            log = (directory / 'logs/server.log').read_text(encoding='utf-8')
            if 'offloaded %d/29 layers to GPU' % layers not in log:
                raise ValueError('GPU layer allocation not confirmed')
            if windows and 'using device Vulkan0 (Intel(R) Iris(R) Xe Graphics)' not in log:
                raise ValueError('Intel Vulkan device not confirmed')
            if not re.search(r'flash_attn\s*= enabled', log):
                raise ValueError('Flash Attention not confirmed')
            if primary:
                profile = stage['profile']
                if not profile:
                    raise ValueError('Missing separate profile')
                diagnostic = load(directory.joinpath(*PureWindowsPath(profile['performance_source']).parts))
                audit_cell(diagnostic)
                counts['profile_requests_excluded'] += len(diagnostic['requests'])
                quality = load(directory / 'quality.json')
                if [{k: t[k] for k in ['category', 'prompt', 'expected']} for t in quality['tasks']] != tasks:
                    raise ValueError('Quality suite changed')
                correct = sum(t['answer'].strip().casefold() == t['expected'].casefold() for t in quality['tasks'])
                if correct != quality['correct'] or correct != stage['quality_correct']:
                    raise ValueError('Quality score differs from saved answers')
    return dict(counts, primary_and_recheck_output_tokens=64 * (counts['primary_requests'] + counts['reference_recheck_requests']),
                effective_slot_context_checked=True, gpu_offload_confirmed=True,
                hypothesis_timestamps_checked=True, dataset_hashes_verified=True,
                raw_metrics_recomputed=True, quality_scores_recomputed=True, errors=[], performance_sources=sources)
