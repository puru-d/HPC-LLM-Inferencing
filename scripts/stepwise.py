#!/usr/bin/env python3
"""Three bounded experiments: profile, hypothesise, change one setting, measure."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import subprocess
import time

import study as lab

ROOT = lab.ROOT
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
FIXED = {'context_tokens': 8192, 'kv_precision': 'f16', 'cpu_threads': 4,
         'batch_tokens': 512, 'microbatch_tokens': 128, 'flash_attention': 'on',
         'external_prompt_cache_mib': 0, 'temperature': 0, 'seed': 42}
EXPERIMENTS = {
    'quantization': {'id': '01_quantization', 'title': 'Weight precision', 'clients': 1,
                     'workloads': ['short_unique', 'long_unique'], 'change': 'precision',
                     'boundary': 'One client; unrelated 128- and 1024-token inputs. This is the initial baseline.'},
    'batching': {'id': '02_batching', 'title': 'Concurrent serving', 'clients': 4,
                 'workloads': ['short_unique', 'long_unique'], 'change': 'slots',
                 'boundary': 'Carry forward the selected weights, then establish a NEW baseline at four clients. No speedup is claimed across the load change.'},
    'cache': {'id': '03_cache', 'title': 'Prefix reuse', 'clients': 4,
              'workloads': ['long_unique', 'long_shared'], 'change': 'cache_prompt',
              'boundary': 'Carry forward selected weights and slots. Establish a NEW baseline including shared prefixes; the unrelated-input control remains.'}}


def now():
    return datetime.datetime.now(IST).isoformat()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dataset_digest(path):
    import hashlib
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def differences(before, after):
    return {k: {'before': before.get(k), 'after': after.get(k)}
            for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)}


def require_one_change(before, after, field):
    changed = differences(before, after)
    if set(changed) != {field}:
        raise ValueError('Expected only %s to change; got %s' % (field, changed))
    return changed


def paging(monitor):
    before = monitor['vm_before'].get('output', '')
    after = monitor['vm_after'].get('output', '')
    page = re.search(r'page size of (\d+) bytes', before)
    values = {}
    for name in ['Swapins', 'Swapouts']:
        a = re.search(r'^%s:\s+(\d+)' % name, before, re.M)
        b = re.search(r'^%s:\s+(\d+)' % name, after, re.M)
        if a and b and page:
            values[name.lower() + '_mib'] = (int(b[1]) - int(a[1])) * int(page[1]) / 2**20
    return values


def summarise(cells):
    result = {}
    for workload in sorted({c['workload'] for c in cells}):
        runs = [c for c in cells if c['workload'] == workload]
        rows = [r for c in runs for r in c['requests'] if r['ok']]
        item = {'repeats': len(runs), 'requests': len(rows)}
        for metric in ['output_tps', 'ttft_median_ms', 'tpot_median_ms',
                       'latency_median_ms', 'peak_rss_mib', 'mean_reused_prompt_tokens']:
            vals = [r['summary'][metric] for r in runs if r['summary'].get(metric) is not None]
            item[metric] = statistics.mean(vals) if vals else None
            item[metric + '_sd'] = statistics.stdev(vals) if len(vals) > 1 else 0
        item['engine_prompt_mean_ms'] = statistics.mean(r['final']['timings']['prompt_ms'] for r in rows)
        item['engine_decode_mean_ms'] = statistics.mean(r['final']['timings']['predicted_ms'] for r in rows)
        gauges = [s['server_metrics'] for c in runs for s in c['monitor']['samples'] if s.get('server_metrics')]
        for gauge in ['requests_processing', 'requests_deferred']:
            vals = [s[gauge] for s in gauges if gauge in s]
            item[gauge + '_max'] = max(vals) if vals else None
        item['queue_samples'] = len(gauges)
        for counter in ['swapins_mib', 'swapouts_mib']:
            vals = [paging(c['monitor'])[counter] for c in runs if counter in paging(c['monitor'])]
            item[counter] = statistics.mean(vals) if vals else None
        result[workload] = item
    return result


def audit_cell(cell):
    if cell['summary']['failures'] or len(cell['requests']) != cell['n_requests']:
        raise ValueError('Failed or missing requests')
    for row in cell['requests']:
        if not row['ok'] or row['output_tokens'] != cell['n_predict']:
            raise ValueError('Unexpected output length')
        if len(row['token_ids']) != cell['n_predict'] or row['final'].get('truncated'):
            raise ValueError('Token accounting error or context truncation')
        if not cell['cache_prompt'] and row['final']['timings'].get('cache_n', 0) != 0:
            raise ValueError('Unexpected prefix reuse in a reuse-disabled run')


def condition_slots(config, experiment, workload):
    prompts = WORKLOADS[workload]
    # Prime only the prefix, not any exact measured prompt. Both cache stages
    # receive identical preconditioning on every slot, outside the timer.
    prompt = WORKLOADS['long_shared'][0][:960] if experiment == 'cache' else prompts[0]
    payloads = [dict(prompt=prompt, n_predict=1 if experiment == 'cache' else 8,
                     temperature=0, seed=42, ignore_eos=True, cache_prompt=False,
                     return_tokens=True, id_slot=slot) for slot in range(config['slots'])]
    with concurrent.futures.ThreadPoolExecutor(max_workers=config['slots']) as pool:
        replies = list(pool.map(lab.stream_request, payloads))
    if not all(r['ok'] for r in replies):
        raise RuntimeError('Preconditioning failed: ' + str(replies))


def quality(config, clients):
    tasks = json.loads((ROOT / 'data/quality_tasks.json').read_text())
    def ask(task):
        reply = lab.api('/v1/chat/completions', {'messages': [
            {'role': 'system', 'content': 'Reply with only the answer. Do not explain or add punctuation.'},
            {'role': 'user', 'content': task['prompt']}], 'max_tokens': 32,
            'temperature': 0, 'seed': 42, 'cache_prompt': config['cache_prompt']})
        answer = reply['choices'][0]['message']['content'] or ''
        return dict(task, answer=answer, correct=answer.strip().casefold() == task['expected'].casefold(), response=reply)
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        rows = list(pool.map(ask, tasks))
    return {'correct': sum(r['correct'] for r in rows), 'total': len(rows),
            'clients': clients, 'tasks': rows, 'scope': 'Small exact-match sanity suite, not broad quality equivalence.'}


def profile(meta, directory, stage_id, experiment, config, protocol):
    workload = 'long_shared' if experiment == 'cache' else 'long_unique'
    condition_slots(config, experiment, workload)
    if lab.WINDOWS:
        return windows_profile(meta, directory, stage_id, experiment, config, protocol, workload)
    path = directory / 'profile' / 'cpu_sample.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    sampler = subprocess.Popen(['/usr/bin/sample', str(meta['pid']), '5', '1', '-file', str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        cell = lab.run_cell(meta, stage_id + '_profile', WORKLOADS[workload][:6],
                            EXPERIMENTS[experiment]['clients'], config['cache_prompt'], 0,
                            output=protocol['output_tokens'], result_dir=path.parent,
                            collect_server_metrics=True)
        audit_cell(cell)
        output, _ = sampler.communicate(timeout=20)
    finally:
        if sampler.poll() is None:
            sampler.terminate()
            sampler.wait(timeout=10)
    text = path.read_text() if path.exists() else ''
    main = re.search(r'(\d+) Thread_\d+.*com\.apple\.main-thread', text)
    wait = re.search(r'(\d+) -\[_MTLCommandBuffer waitUntilCompleted\]', text)
    result = {'tool': 'macOS sample', 'sample_seconds': 5, 'exit_code': sampler.returncode,
              'output': output.decode(errors='replace'), 'workload': workload,
              'main_thread_samples': int(main[1]) if main else None,
              'metal_wait_samples': int(wait[1]) if wait else None,
              'performance_source': 'profile/' + ('%s_profile_c%d_r0.json' % (stage_id, EXPERIMENTS[experiment]['clients'])),
              'interpretation': 'Stack samples locate CPU-side waits; they do not measure GPU occupancy or bandwidth. Profiling requests are excluded from benchmark summaries.'}
    write(path.parent / 'profile_summary.json', result)
    if result['exit_code'] != 0 or not text:
        raise RuntimeError('Profiler failed; preserve the evidence and investigate before continuing.')
    return result


def windows_profile(meta, directory, stage_id, experiment, config, protocol, workload):
    directory = directory / 'profile'
    clients = EXPERIMENTS[experiment]['clients']
    label = stage_id + '_profile'
    process = lab.psutil.Process(meta['pid'])
    before = {thread.id: thread.user_time + thread.system_time for thread in process.threads()}
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        measured = pool.submit(lab.run_cell, meta, label, WORKLOADS[workload][:6],
                               clients, config['cache_prompt'], 0, output=protocol['output_tokens'],
                               result_dir=directory, collect_server_metrics=True)
        time.sleep(5)
        after = process.threads()
        duration = time.perf_counter() - started
        cell = measured.result()
    audit_cell(cell)
    threads = [{'thread_id': t.id, 'cpu_ms': 1000 * (t.user_time + t.system_time - before[t.id])}
               for t in after if t.id in before]
    result = {'tool': 'Windows per-thread CPU time via psutil', 'sample_seconds': duration,
              'diagnostic_wall_seconds': cell['summary']['wall_s'], 'workload': workload,
              'cpu_ms': sum(t['cpu_ms'] for t in threads),
              'threads': sorted(threads, key=lambda t: t['cpu_ms'], reverse=True),
              'performance_source': 'profile/%s_c%d_r0.json' % (label, clients),
              'interpretation': 'CPU time accrued over about five seconds, including any idle time after the diagnostic requests finished. CPU time does not identify call stacks, wait causes or GPU occupancy.'}
    write(directory / 'profile_summary.json', result)
    return result


def evidence(previous):
    if previous is None:
        return {'source': 'Initial baseline: no previous measurements in this experiment.'}
    return {'previous_stage': previous['stage_id'], 'workloads': previous['workloads'],
            'profile': previous.get('profile'), 'source_directory': previous['directory']}


def run_stage(run_dir, experiment, stage_id, config, protocol, hypothesis, previous=None,
              recheck=False, smoke=False):
    exp = EXPERIMENTS[experiment]
    directory = run_dir / exp['id'] / stage_id
    directory.mkdir(parents=True)
    change = require_one_change(previous['config'], config, exp['change']) if previous else {}
    declaration = {'stage_id': stage_id, 'experiment': experiment, 'written_at': now(),
                   'kind': 'baseline_recheck' if recheck else 'baseline' if previous is None else 'one_change',
                   'hypothesis': hypothesis, 'evidence_before_change': evidence(previous),
                   'config': config, 'changed_fields': change, 'fixed': FIXED,
                   'clients': exp['clients'], 'workloads': exp['workloads'],
                   'input_dataset_sha256': protocol['workloads_sha256'],
                   'output_tokens': protocol['output_tokens'],
                   'repeats': 1 if recheck or smoke else protocol['repeats']}
    if previous:
        representative = previous['workloads'].get('long_shared', previous['workloads'].get('long_unique'))
        declaration['observation'] = ('Previous long-input results: %.2f output tok/s; median TTFT %.1f ms; '
            'mean engine prompt %.1f ms and generation %.1f ms; sampled queue maximum %s; '
            'mean logical swap-in volume %s MiB/run. The prior CPU profile is linked above; '
            'these observations motivate a test, not a claim of measured GPU bandwidth.' %
            (representative['output_tps'], representative['ttft_median_ms'],
             representative['engine_prompt_mean_ms'], representative['engine_decode_mean_ms'],
             representative['requests_deferred_max'], representative['swapins_mib']))
    else:
        declaration['observation'] = 'Establish this experiment\'s reference under the declared workload before claiming any gain.'
    write(directory / 'hypothesis.json', declaration)
    print('\n%s | %s | changes: %s\nHypothesis: %s' % (exp['title'], stage_id, change or 'new baseline', hypothesis), flush=True)
    cells = []
    with lab.server(config['precision'], config['slots'], 'server', log_dir=directory / 'logs', verbose=True) as meta:
        lab.warmup()
        thermal_before = lab.thermal()
        for repeat in range(1, declaration['repeats'] + 1):
            workloads = exp['workloads'][:1] if smoke else list(exp['workloads'])
            random.Random(300 + repeat).shuffle(workloads)
            for workload in workloads:
                condition_slots(config, experiment, workload)
                started_at = now()
                cell = lab.run_cell(meta, stage_id + '_' + workload,
                                    WORKLOADS[workload][:protocol['requests']], exp['clients'],
                                    config['cache_prompt'], repeat, output=protocol['output_tokens'],
                                    result_dir=directory / 'results', collect_server_metrics=True)
                cell['workload'] = workload
                cell['measurement_call_started_at'] = started_at
                audit_cell(cell)
                filename = '%s_%s_c%d_r%d.json' % (stage_id, workload, exp['clients'], repeat)
                write(directory / 'results' / filename, cell)
                cells.append(cell)
        checked_quality = None if recheck or smoke else quality(config, exp['clients'])
        if checked_quality:
            write(directory / 'quality.json', checked_quality)
            print('%s quality: %d/%d' % (stage_id, checked_quality['correct'], checked_quality['total']), flush=True)
        sampled = None if recheck or smoke else profile(meta, directory, stage_id, experiment, config, protocol)
        thermal_after = lab.thermal()
    result = {'stage_id': stage_id, 'experiment': experiment, 'config': config,
              'directory': str(directory.relative_to(ROOT)), 'hypothesis': declaration,
              'workloads': summarise(cells), 'profile': sampled,
              'quality_correct': checked_quality['correct'] if checked_quality else None,
              'quality_total': checked_quality['total'] if checked_quality else None,
              'thermal_before': thermal_before, 'thermal_after': thermal_after,
              'completed_at': now(), 'requests': sum(len(c['requests']) for c in cells),
              'weight_file_bytes': lab.FILES[config['precision']].stat().st_size,
              'excluded_profile_requests': 0 if sampled is None else 6}
    write(directory / 'stage_summary.json', result)
    return result


def select(stages, workloads):
    """Predeclared objective: equal-weight geometric throughput; quality gate."""
    baseline = stages[0]
    scored = []
    for stage in stages:
        ratio = math.exp(statistics.mean(math.log(stage['workloads'][w]['output_tps'] /
                                                   baseline['workloads'][w]['output_tps']) for w in workloads))
        eligible = stage['quality_correct'] >= baseline['quality_correct']
        scored.append({'stage_id': stage['stage_id'], 'throughput_score': ratio,
                       'quality_eligible': eligible, 'quality_correct': stage['quality_correct']})
    eligible = [s for s in scored if s['quality_eligible']]
    selected = max(eligible, key=lambda s: s['throughput_score'])
    return next(s for s in stages if s['stage_id'] == selected['stage_id']), scored


def experiment(run_dir, name, start_config, protocol):
    exp = EXPERIMENTS[name]
    directory = run_dir / exp['id']
    objective = ('Lower shared-prefix mean median TTFT, with no loss on the fixed sanity suite; report the unrelated-input control separately.' if name == 'cache' else
                 'Equal-weight geometric mean of output-throughput ratios, with no loss on the fixed sanity suite. Point-estimate selection does not establish significance or an SLO.')
    write(directory / 'experiment.json', dict(exp, name=name, baseline_config=start_config,
          selection_objective=objective,
          declared_before_baseline=now()))
    if name == 'quantization':
        trials = [('A0_fp16', start_config, 'Measure the starting system and profile it before choosing an optimisation.'),
                  ('A1_q8', dict(start_config, precision='q8_0'), 'Reducing weight bytes may reduce memory pressure and generation time. Compare with the recorded FP16 profile and paging counters; check quality.'),
                  ('A2_q4', dict(start_config, precision='q4_k_m'), 'Further reducing weight bytes may improve throughput beyond Q8. Kernel overhead or quality changes could offset the saving.')]
    elif name == 'batching':
        trials = [('B0_one_slot', start_config, 'At four clients, one serving slot may create a queue. Measure deferred requests and first-token latency.'),
                  ('B1_four_slots', dict(start_config, slots=4), 'Admitting four active sequences may reduce queueing and increase total throughput, while each user may receive tokens more slowly.')]
        if protocol.get('slot_sweep'):
            trials = slot_sweep_trials(start_config)
    else:
        trials = [('C0_reuse_off', start_config, 'Measure long shared and unrelated inputs with identical slot priming, but no prompt reuse.'),
                  ('C1_reuse_on', dict(start_config, cache_prompt=True), 'Reusing the shared prefix may reduce prefill and TTFT. The unrelated-input control should have little reusable work; decoding remains necessary.')]
    stages = []
    for stage_id, config, hypothesis in trials:
        stages.append(run_stage(run_dir, name, stage_id, config, protocol, hypothesis,
                                previous=stages[-1] if stages else None))
    if name == 'cache':
        base, candidate = stages
        retain = candidate['quality_correct'] >= base['quality_correct'] and candidate['workloads']['long_shared']['ttft_median_ms'] < base['workloads']['long_shared']['ttft_median_ms']
        chosen = candidate if retain else base
        scores = [{'stage_id': s['stage_id'], 'shared_ttft_ms': s['workloads']['long_shared']['ttft_median_ms'],
                   'quality_correct': s['quality_correct']} for s in stages]
        reason = 'Prefer reuse for shared-prefix traffic only if its TTFT decreases without a sanity-suite regression; report the unrelated-input control separately.'
    else:
        chosen, scores = select(stages, exp['workloads'])
        reason = 'Choose the highest declared throughput score among quality-eligible stages. Report all per-workload latency tradeoffs and run variation; this is not a universal optimum.'
    decision = {'selected_stage': chosen['stage_id'], 'selected_config': chosen['config'],
                'reason': reason, 'scores': scores, 'written_at': now(),
                'next_step': 'Carry selected weights into a NEW four-client baseline.' if name == 'quantization' else
                             'Carry selected weights and slots into a NEW shared-prefix baseline.' if name == 'batching' else
                             'Conclude the three-experiment study. No further techniques are required to force an improvement.'}
    if protocol.get('slot_sweep'):
        decision['next_step'] = 'Conclude the predeclared one/two/four-slot extension. Report throughput, waiting and streaming tradeoffs without claiming a universal optimum.'
    write(directory / 'decision.json', decision)
    print('DECISION %s: retain %s; all trial results remain recorded.' % (name, chosen['stage_id']), flush=True)
    recheck = run_stage(run_dir, name, 'reference_recheck', start_config, protocol,
                        'Repeat the original reference once after the trials to expose time-dependent drift; do not pool it into the original baseline.', recheck=True)
    return {'name': name, 'stages': stages, 'decision': decision, 'reference_recheck': recheck}


def slot_sweep_trials(start_config):
    """Four clients throughout; only active serving capacity changes."""
    if start_config != {'precision': 'q4_k_m', 'slots': 1, 'cache_prompt': False}:
        raise ValueError('Slot sweep requires Q4_K_M, one initial slot and reuse off')
    return [
        ('S0_one_slot', start_config.copy(), 'At four clients and one active slot, queueing may dominate TTFT; establish a fresh reference.'),
        ('S1_two_slots', dict(start_config, slots=2), 'Two active slots may reduce queueing and increase total throughput, while increasing per-user TPOT. Test for an intermediate tradeoff.'),
        ('S2_four_slots', dict(start_config, slots=4), 'Four active slots may further reduce queueing, but additional concurrent work may worsen TPOT or cease improving throughput. Retain any regression.')]


def main():
    global WORKLOADS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--experiment', choices=['all'] + list(EXPERIMENTS), default='all')
    parser.add_argument('--precision', choices=list(lab.FILES), default='q4_k_m')
    parser.add_argument('--slots', type=int, choices=[1, 4], default=4)
    parser.add_argument('--slot-sweep', action='store_true',
                        help='Fresh Q4_K_M/reuse-off batching extension: 1 -> 2 -> 4 slots, four clients; preserves main latest pointer')
    args = parser.parse_args()
    if args.slot_sweep and (args.mode != 'run' or args.experiment != 'batching' or args.precision != 'q4_k_m'):
        parser.error('--slot-sweep requires run --experiment batching --precision q4_k_m')
    if args.mode == 'plan':
        paths = {'quantization': 'A0 FP16 -> A1 Q8 -> A2 Q4 (one client, one slot, reuse off)',
                 'batching': 'B0 one slot -> B1 four slots (selected weights, four clients, reuse off)',
                 'cache': 'C0 reuse off -> C1 reuse on (selected weights/slots, four clients)'}
        for name, exp in EXPERIMENTS.items():
            print(exp['id'], '|', exp['boundary'], '| only change:', exp['change'])
            print('  ' + paths[name])
        return
    if not lab.WINDOWS and (platform.system() != 'Darwin' or platform.machine() != 'arm64'):
        parser.error('Use Apple Silicon macOS or Windows x64 with Intel Vulkan graphics.')
    source = ROOT / 'data/workloads.json'
    WORKLOADS = json.loads(source.read_text())['workloads']
    protocol = {'schema_version': 1, 'repeats': 3, 'requests': 12, 'output_tokens': 64,
                'workloads_sha256': dataset_digest(source), 'quality_tasks_sha256': dataset_digest(ROOT / 'data/quality_tasks.json'),
                'fixed': FIXED, 'created_at': now(), 'machine': platform.platform(),
                'profile': 'Separate 5-second CPU stack sample at each stage; 6 profile requests excluded from performance.'}
    protocol['backend'] = 'Intel CPU + Vulkan' if lab.WINDOWS else 'Metal'
    if lab.WINDOWS:
        protocol.update(gpu_layers=lab.WINDOWS_GPU_LAYERS, profile='Separate five-second Windows per-thread CPU-time diagnostic; six diagnostic requests excluded from primary measurements.')
    if args.slot_sweep:
        protocol.update(slot_sweep=True, slot_sequence=[1, 2, 4], clients=4,
                        selection_policy='Equal-weight geometric throughput ratio across short/long workloads, quality gate; report TTFT and TPOT separately. No universal optimum or SLO claimed.')
    run_id = ('win-' if lab.WINDOWS else 'm1-') + datetime.datetime.now(IST).strftime('%Y%m%d-%H%M%S')
    run_dir = ROOT / ('tmp/stepwise-smoke' if args.mode == 'smoke' else 'experiments/runs') / run_id
    run_dir.mkdir(parents=True)
    write(run_dir / 'protocol.json', protocol)
    provenance = run_dir / 'provenance'
    provenance.mkdir()
    for p in [Path(__file__), ROOT / 'scripts/study.py', source, ROOT / 'data/quality_tasks.json']:
        shutil.copy2(p, provenance / p.name)
    for name in ['workloads.json', 'quality_tasks.json']:
        (provenance / name).write_bytes((ROOT / 'data' / name).read_bytes().replace(b'\r\n', b'\n'))
    if args.mode == 'smoke':
        protocol.update(requests=4, output_tokens=16)
        run_stage(run_dir, 'batching', 'smoke', {'precision': 'q4_k_m', 'slots': 1, 'cache_prompt': False}, protocol, 'Check paths, token accounting and queue gauges before the real study.', smoke=True)
        print('SMOKE PASSED:', run_dir, flush=True)
        return
    print('RUN DIRECTORY:', run_dir, flush=True)
    for precision, path in lab.FILES.items():
        expected = json.loads((ROOT / 'data/model_manifest.json').read_text())[path.name]
        if digest(path) != expected['sha256']:
            raise RuntimeError('Weight hash mismatch: ' + precision)
    lab.hardware(run_dir / 'hardware.json')
    manifest = {'run_id': run_id, 'status': 'running', 'started_at': now(),
                'requested_experiments': args.experiment, 'protocol': protocol,
                'experiments': [], 'model_manifest': json.loads((ROOT / 'data/model_manifest.json').read_text())}
    write(run_dir / 'run.json', manifest)
    config = {'precision': 'fp16' if args.experiment in ['all', 'quantization'] else args.precision,
              'slots': args.slots if args.experiment == 'cache' else 1, 'cache_prompt': False}
    try:
        for name in EXPERIMENTS:
            if args.experiment not in ['all', name]:
                continue
            result = experiment(run_dir, name, config.copy(), protocol)
            manifest['experiments'].append(result)
            config = result['decision']['selected_config'].copy()
            write(run_dir / 'run.json', manifest)
        manifest.update(status='complete', completed_at=now())
    except BaseException as exc:
        manifest.update(status='failed', error=str(exc), failed_at=now())
        write(run_dir / 'run.json', manifest)
        raise
    write(run_dir / 'run.json', manifest)
    pointer = 'experiments/latest-slot-sweep.json' if args.slot_sweep else 'experiments/latest.json'
    if lab.WINDOWS:
        pointer = 'experiments/latest-windows-slot-sweep.json' if args.slot_sweep else 'experiments/latest-windows.json'
    write(ROOT / pointer, {'run_directory': str(run_dir.relative_to(ROOT)),
                                            'completed_at': manifest['completed_at'],
                                            'experiments': [e['name'] for e in manifest['experiments']]})
    print('COMPLETE:', run_dir, flush=True)


if __name__ == '__main__':
    main()
