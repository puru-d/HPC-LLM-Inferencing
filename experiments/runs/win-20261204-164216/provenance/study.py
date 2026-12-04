#!/usr/bin/env python3
"""Offline llama.cpp serving study. Python 3.8+, standard library only."""
import argparse
import concurrent.futures
import contextlib
import datetime
import functools
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import random
import re
import socket
import statistics
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'vendor/llama-b12893'
WINDOWS = platform.system() == 'Windows'
if WINDOWS:
    ENGINE = ROOT / 'vendor/llama-b12893-win-vulkan'
    import psutil
SERVER = ENGINE / ('llama-server.exe' if WINDOWS else 'llama-server')
WINDOWS_GPU_LAYERS = 14
MODEL_REV = '91cad51170dc346986eccefdc2dd33a9da36ead9'
PORT = 18765
FILES = {q: ROOT / ('models/qwen2.5-1.5b-instruct-' + q + '.gguf')
         for q in ('fp16', 'q8_0', 'q4_k_m')}


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n')


def command(args, timeout=15):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return {'command': args, 'code': p.returncode, 'output': p.stdout}
    except Exception as e:
        return {'command': args, 'error': str(e)}


@functools.lru_cache(maxsize=1)
def intel_vulkan_device():
    listed = command([str(SERVER), '--list-devices'])
    output = listed.get('output', '')
    devices = re.findall(r'^\s*(Vulkan\d+):\s+(Intel[^\r\n]+)', output, re.M)
    if listed.get('code') != 0 or len(devices) != 1:
        raise RuntimeError('Expected one Intel Vulkan device: ' + str(listed))
    return devices[0]


def api(path, data=None, timeout=180):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=timeout)
    try:
        body = None if data is None else json.dumps(data).encode()
        conn.request('GET' if data is None else 'POST', path, body,
                     {'Content-Type': 'application/json'})
        r = conn.getresponse()
        raw = r.read()
        if r.status != 200:
            raise RuntimeError('%s HTTP %d: %s' % (path, r.status, raw[:500]))
        return json.loads(raw)
    finally:
        conn.close()


def percentile(values, p):
    vals = sorted(values)
    if not vals:
        return None
    pos = (len(vals) - 1) * p
    lo = int(pos)
    return vals[lo] + (vals[min(lo + 1, len(vals) - 1)] - vals[lo]) * (pos - lo)


def stream_request(payload):
    """Count token IDs, not SSE chunks. TTFT starts immediately before HTTP send."""
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=180)
    start = time.perf_counter()
    token_times, token_ids, texts = [], [], []
    final = {}
    try:
        conn.request('POST', '/completion', json.dumps(dict(payload, stream=True)),
                     {'Content-Type': 'application/json'})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError('HTTP %d: %s' % (r.status, r.read()[:500]))
        while True:
            line = r.readline()
            if not line:
                break
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if 'error' in event:
                raise RuntimeError(str(event['error']))
            ids = event.get('tokens', [])
            if ids:
                now = time.perf_counter()
                token_times.extend([now] * len(ids))
                token_ids.extend(ids)
            texts.append(event.get('content', ''))
            if event.get('stop'):
                final = event
                break
        end = time.perf_counter()
        if not final:
            raise RuntimeError('Stream closed without final stop event')
        if not token_times:
            raise RuntimeError('No streamed token IDs; cannot measure TTFT')
        n = final.get('timings', {}).get('predicted_n', len(token_ids))
        if n != len(token_ids):
            raise RuntimeError('Token accounting mismatch: %s vs %s' % (n, len(token_ids)))
        return {'ok': True, 'latency_s': end - start,
                'ttft_s': token_times[0] - start,
                'tpot_s': ((token_times[-1] - token_times[0]) / (n - 1)) if n > 1 else None,
                'output_tokens': n, 'token_ids': token_ids,
                'token_offsets_s': [t - start for t in token_times],
                'content': ''.join(texts), 'final': final}
    except Exception as e:
        return {'ok': False, 'error': str(e), 'latency_s': time.perf_counter() - start}
    finally:
        conn.close()


def server_metrics():
    """Read queue gauges without interpreting them as GPU utilisation."""
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=2)
    wanted = {'llamacpp:requests_processing', 'llamacpp:requests_deferred',
              'llamacpp:n_busy_slots_per_decode'}
    try:
        conn.request('GET', '/metrics')
        response = conn.getresponse()
        body = response.read().decode()
        if response.status != 200:
            raise RuntimeError('Metrics HTTP %d' % response.status)
        values = {}
        for line in body.splitlines():
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0] in wanted:
                values[parts[0].split(':', 1)[1]] = float(parts[1])
        return values
    finally:
        conn.close()


class Monitor:
    """RSS and system VM snapshots. RSS is not unique physical GPU memory."""
    def __init__(self, pid, collect_metrics=False):
        self.pid, self.samples = pid, []
        self.collect_metrics = collect_metrics
        self.stop_event = threading.Event()

    def poll(self):
        while not self.stop_event.is_set():
            rec = {'time': time.time()}
            try:
                if WINDOWS:
                    rec.update(rss_mib=self.process.memory_info().rss / 2**20,
                               cpu_percent=self.process.cpu_percent())
                else:
                    p = subprocess.run(['/bin/ps', '-o', 'rss=,%cpu=', '-p', str(self.pid)],
                                       capture_output=True, text=True, timeout=5)
                    parts = p.stdout.split()
                    if len(parts) == 2:
                        rec.update(rss_mib=int(parts[0]) / 1024, cpu_percent=float(parts[1]))
            except Exception as e:
                rec['error'] = str(e)
            if self.collect_metrics:
                try:
                    rec['server_metrics'] = server_metrics()
                except Exception as e:
                    rec['metrics_error'] = str(e)
            self.samples.append(rec)
            self.stop_event.wait(1)

    def __enter__(self):
        if WINDOWS:
            self.process = psutil.Process(self.pid)
        self.vm_before, self.swap_before = self.memory_snapshot()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join(timeout=6)
        self.vm_after, self.swap_after = self.memory_snapshot()

    def memory_snapshot(self):
        if WINDOWS:
            return (psutil.virtual_memory()._asdict(),
                    {'used_bytes': psutil.swap_memory().used})
        return command(['/usr/bin/vm_stat']), command(['/usr/sbin/sysctl', 'vm.swapusage'])

    def result(self):
        rss = [s['rss_mib'] for s in self.samples if 'rss_mib' in s]
        return {'samples': self.samples, 'peak_rss_mib': max(rss) if rss else None,
                'vm_before': self.vm_before, 'vm_after': self.vm_after,
                'swap_before': self.swap_before, 'swap_after': self.swap_after}


@contextlib.contextmanager
def server(q, slots, label, ctx=8192, kv='f16', log_dir=None, verbose=False):
    expected = json.loads((ROOT / 'data/model_manifest.json').read_text())[FILES[q].name]
    if FILES[q].stat().st_size != expected['size']:
        raise RuntimeError('Model download is incomplete: ' + str(FILES[q]))
    # A fixed total KV budget makes slot-count comparisons interpretable.
    layers = WINDOWS_GPU_LAYERS if WINDOWS else 99
    args = [str(SERVER), '-m', str(FILES[q]), '--host', '127.0.0.1',
            '--port', str(PORT), '-ngl', str(layers), '-t', '4', '-tb', '4',
            '-c', str(ctx), '-np', str(slots), '-b', '512', '-ub', '128',
            '--cont-batching', '--cache-ram', '0', '--metrics', '--slots',
            '--no-context-shift', '-ctk', kv, '-ctv', kv, '--flash-attn', 'on']
    if WINDOWS:
        args += ['--device', intel_vulkan_device()[0]]
    if verbose or label.startswith(('capacity_', 'profile')):
        args += ['-lv', '4']
    logpath = (Path(log_dir) if log_dir is not None else ROOT / 'logs') / (label + '.log')
    logpath.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', PORT)) == 0:
            raise RuntimeError('Port %d is occupied; will not stop someone else\'s server' % PORT)
    with logpath.open('w') as log:
        proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        try:
            begin = time.perf_counter()
            while time.perf_counter() - begin < 180:
                if proc.poll() is not None:
                    raise RuntimeError('Server exited %s; see %s' % (proc.returncode, logpath))
                try:
                    api('/health', timeout=2)
                    break
                except Exception:
                    time.sleep(.4)
            else:
                raise RuntimeError('Server startup timeout; see %s' % logpath)
            if WINDOWS:
                startup = logpath.read_text(encoding='utf-8', errors='replace')
                if not re.search(r'using device Vulkan\d+ \(Intel', startup):
                    raise RuntimeError('Intel Vulkan device could not be verified; see %s' % logpath)
                if 'offloaded %d/29 layers to GPU' % layers not in startup:
                    raise RuntimeError('Hybrid layer split could not be verified; see %s' % logpath)
                if not re.search(r'flash_attn\s*= enabled', startup):
                    raise RuntimeError('Flash Attention could not be verified; see %s' % logpath)
            yield {'pid': proc.pid, 'args': args, 'startup_s': time.perf_counter() - begin,
                   'log': str(logpath.relative_to(ROOT)), 'props': api('/props')}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


WORDS = ('memory compute processor tensor cache network matrix vector bandwidth latency '
         'request token parallel sequence server data engine batch thread scheduling '
         'analysis measurement system buffer throughput kernel graph storage model').split()


def prepare_workloads(n=12):
    """Synthetic exact-length token workloads, shared across model quantisations."""
    rng = random.Random(20261201)
    prefix = api('/tokenize', {'content': ' '.join(rng.choices(WORDS, k=1800))})['tokens'][:960]
    workloads = {}
    for name, length in [('short_unique', 128), ('long_unique', 1024),
                         ('short_shared', 128), ('long_shared', 1024)]:
        prompts = []
        for i in range(n):
            # Distinct first tokens prevent unintended reuse in unique workloads.
            body = 'Record %d. ' % (i + 1000)
            body += ' '.join(rng.choices(WORDS, k=2400))
            tokens = api('/tokenize', {'content': body})['tokens']
            if name.endswith('shared'):
                common = prefix[:length - 64]
                tokens = common + tokens[:64]
            else:
                tokens = tokens[:length]
            assert len(tokens) == length
            prompts.append(tokens)
        workloads[name] = prompts
    dump(ROOT / 'data/workloads.json', {'seed': 20261201, 'description':
         'Synthetic token-controlled prompts for performance, not answer quality.',
         'workloads': workloads})
    return workloads


def run_cell(meta, label, prompts, concurrency, cache, repeat, output=64,
             result_dir=None, collect_server_metrics=False):
    payloads = [dict(prompt=p, n_predict=output, temperature=0, seed=42,
                     ignore_eos=True, cache_prompt=cache, return_tokens=True)
                for p in prompts]
    # Cache studies use one explicit slot to make prefix reuse verifiable.
    if label.startswith('cache_'):
        for p in payloads:
            p['id_slot'] = 0
    before = api('/slots')
    with Monitor(meta['pid'], collect_metrics=collect_server_metrics) as mon:
        begin = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = list(pool.map(stream_request, payloads))
        duration = time.perf_counter() - begin
    success = [r for r in rows if r['ok']]
    ttfts = [r['ttft_s'] for r in success]
    lats = [r['latency_s'] for r in success]
    summary = {'successes': len(success), 'failures': len(rows) - len(success),
               'wall_s': duration,
               'output_tps': sum(r['output_tokens'] for r in success) / duration,
               'requests_per_s': len(success) / duration,
               'ttft_median_ms': 1000 * statistics.median(ttfts) if ttfts else None,
               'ttft_p95_ms': 1000 * percentile(ttfts, .95) if ttfts else None,
               'latency_median_ms': 1000 * statistics.median(lats) if lats else None,
               'latency_p95_ms': 1000 * percentile(lats, .95) if lats else None,
               'tpot_median_ms': statistics.median([r['tpot_s'] * 1000 for r in success
                                                   if r['tpot_s'] is not None]) if success else None,
               'peak_rss_mib': mon.result()['peak_rss_mib']}
    summary['mean_prompt_evaluated_tokens'] = statistics.mean(
        r['final']['timings']['prompt_n'] for r in success) if success else None
    summary['mean_reused_prompt_tokens'] = statistics.mean(
        r['final']['timings'].get('cache_n', 0) for r in success) if success else None
    result = {'label': label, 'repeat': repeat, 'concurrency': concurrency,
              'cache_prompt': cache, 'n_requests': len(prompts), 'n_predict': output,
              'input_tokens': len(prompts[0]), 'server': meta,
              'load_model': 'closed-loop: at most C outstanding requests; no fixed arrival rate',
              'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'summary': summary, 'requests': rows, 'monitor': mon.result(),
              'slots_before': before, 'slots_after': api('/slots')}
    directory = Path(result_dir) if result_dir is not None else ROOT / 'results'
    path = directory / ('%s_c%d_r%d.json' % (label, concurrency, repeat))
    dump(path, result)
    print('%s c%d r%d: %.2f output tok/s; median TTFT %.1f ms; failures %d' %
          (label, concurrency, repeat, summary['output_tps'],
           summary['ttft_median_ms'] or 0, summary['failures']), flush=True)
    if summary['failures']:
        raise RuntimeError('Request failures: inspect ' + str(path))
    if any(r['output_tokens'] != output for r in success):
        raise RuntimeError('Output length mismatch: inspect ' + str(path))
    if any(r['final'].get('truncated') for r in success):
        raise RuntimeError('Prompt truncated: inspect ' + str(path))
    return result


def warmup():
    r = stream_request(dict(prompt='Warmup: write a list of numbers.', n_predict=16,
                            temperature=0, ignore_eos=True, cache_prompt=False))
    if not r['ok']:
        raise RuntimeError('Warmup failed: ' + str(r))
    return r


def hardware(output_path=None):
    data = {'platform': platform.platform(), 'client_python': platform.python_version(),
            'model_repository': 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'model_revision': MODEL_REV,
            'engine_release': 'b12893', 'engine_commit': '103b19e9ffff215509c9066a128dfea86cf68069',
            'commands': [command([str(SERVER), '--version'])]}
    if WINDOWS:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        device, description = intel_vulkan_device()
        data.update(cpu=cpu, physical_cores=psutil.cpu_count(logical=False),
                    logical_cores=os.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                    gpu={'device': device, 'description': description})
    else:
        data['commands'].extend(command(c) for c in [
                ['/usr/sbin/sysctl', 'hw.memsize', 'hw.ncpu', 'machdep.cpu.brand_string'],
                ['/usr/bin/sw_vers'], ['/usr/sbin/system_profiler', 'SPHardwareDataType', 'SPDisplaysDataType'],
                ['/usr/bin/pmset', '-g', 'therm'], ['/usr/bin/memory_pressure']])
    # Serial numbers are irrelevant to reproducibility.
    for c in data['commands']:
        if 'output' in c:
            c['output'] = '\n'.join(l for l in c['output'].splitlines()
                                     if not any(k in l for k in ['Serial Number', 'Hardware UUID', 'UDID']))
    dump(output_path if output_path is not None else ROOT / 'data/hardware.json', data)


def thermal():
    if WINDOWS:
        return {'status': 'unavailable', 'reason': 'No Intel thermal counter collected.'}
    return command(['/usr/bin/pmset', '-g', 'therm'])


def pilot():
    hardware()
    with server('q4_k_m', 4, 'pilot') as meta:
        warmup()
        workloads = prepare_workloads()
        result = run_cell(meta, 'pilot_short', workloads['short_unique'][:4], 2, False, 0, 16)
        dump(ROOT / 'data/pilot_response.json', result['requests'][0])


def study(repeats=3, requests=12):
    hardware()
    w = json.loads((ROOT / 'data/workloads.json').read_text())['workloads']
    # Interleave configurations across repetitions to reduce ordering/thermal bias.
    for rep in range(1, repeats + 1):
        configs = [('fp16', 1), ('q8_0', 1), ('q4_k_m', 1), ('q4_k_m', 4)]
        random.Random(69 + rep).shuffle(configs)
        for q, slots in configs:
            with server(q, slots, '%s_p%d_r%d' % (q, slots, rep)) as meta:
                warmup()
                cells = []
                if q != 'q4_k_m':
                    cells = [(name, 1) for name in ('short_unique', 'long_unique')]
                else:
                    cells = [(name, c) for name in ('short_unique', 'long_unique')
                             for c in (1, 2, 4)]
                random.Random(rep * 100 + slots).shuffle(cells)
                for name, c in cells:
                    label = '%s_p%d_%s' % (q, slots, name)
                    path = ROOT / 'results' / ('%s_c%d_r%d.json' % (label, c, rep))
                    if not path.exists():
                        run_cell(meta, label, w[name][:requests], c, False, rep)
        # Prefix reuse: matched warm slots, common prefixes, unique suffixes, C=1.
        with server('q4_k_m', 1, 'cache_r%d' % rep) as meta:
            warmup()
            cells = [(name, enabled) for name in w for enabled in (False, True)]
            random.Random(rep + 200).shuffle(cells)
            for name, enabled in cells:
                label = 'cache_%s_%s' % ('on' if enabled else 'off', name)
                path = ROOT / 'results' / ('%s_c1_r%d.json' % (label, rep))
                if path.exists():
                    continue
                # Match preconditioning; disabled requests still fully recompute.
                prime = stream_request(dict(prompt=w[name][0], n_predict=1, temperature=0,
                                            ignore_eos=True, cache_prompt=False, id_slot=0))
                if not prime['ok']:
                    raise RuntimeError(str(prime))
                # Exclude the exact primed request: measure common-prefix reuse, not an exact hit.
                run_cell(meta, label, w[name][1:requests], 1, enabled, rep)
        with server('q4_k_m', 4, 'combined_r%d' % rep) as meta:
            warmup()
            for slot in range(4):
                prime = stream_request(dict(prompt=w['long_shared'][0], n_predict=1,
                                            temperature=0, ignore_eos=True,
                                            cache_prompt=False, id_slot=slot))
                if not prime['ok']:
                    raise RuntimeError(str(prime))
            run_cell(meta, 'combined_long_shared', w['long_shared'][1:requests], 4, True, rep)


def quality():
    rng = random.Random(913)
    tasks = []
    for op in ('+', '-', '*'):
        for i in range(8):
            a, b = rng.randint(2, 30), rng.randint(2, 20)
            expected = a + b if op == '+' else a - b if op == '-' else a * b
            tasks.append({'category': 'arithmetic', 'prompt': 'Calculate %d %s %d.' % (a, op, b),
                          'expected': str(expected)})
    for country, capital in [('France', 'Paris'), ('Japan', 'Tokyo'), ('Italy', 'Rome'),
                             ('India', 'New Delhi'), ('Spain', 'Madrid'), ('Germany', 'Berlin'),
                             ('Canada', 'Ottawa'), ('Australia', 'Canberra')]:
        tasks.append({'category': 'factual', 'prompt': 'What is the capital of %s?' % country,
                      'expected': capital})
    for i in range(8):
        code = str(rng.randint(1000, 9999))
        tasks.append({'category': 'extraction', 'prompt':
                      'Extract the value of order_id from this record: {"status":"ready","order_id":%s,"items":3}' % code,
                      'expected': code})
    dump(ROOT / 'data/quality_tasks.json', tasks)
    for q in ('fp16', 'q8_0', 'q4_k_m'):
        target = ROOT / 'results' / ('quality_' + q + '.json')
        if target.exists():
            continue
        with server(q, 1, 'quality_' + q) as meta:
            warmup()
            rows = []
            for task in tasks:
                reply = api('/v1/chat/completions', {'messages': [
                    {'role': 'system', 'content': 'Reply with only the answer. Do not explain or add punctuation.'},
                    {'role': 'user', 'content': task['prompt']}],
                    'max_tokens': 32, 'temperature': 0, 'seed': 42, 'cache_prompt': False})
                answer = reply['choices'][0]['message']['content'] or ''
                correct = answer.strip().casefold() == task['expected'].casefold()
                rows.append(dict(task, answer=answer, correct=correct, response=reply))
            dump(target, {'model': q, 'server': meta, 'tasks': rows,
                          'correct': sum(t['correct'] for t in rows), 'total': len(rows),
                          'scope': 'Small exact-match sanity suite; not a general quality benchmark.'})
            print('Quality %s: %d/%d exact match' % (q, sum(t['correct'] for t in rows), len(rows)), flush=True)


def extras():
    w = json.loads((ROOT / 'data/workloads.json').read_text())['workloads']
    # Separate profiler run: sampling overhead is excluded from headline results.
    with server('q4_k_m', 4, 'profile') as meta:
        warmup()
        sample = subprocess.Popen(['/usr/bin/sample', str(meta['pid']), '10', '1', '-file',
                                   str(ROOT / 'logs/cpu_sample.txt')],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        run_cell(meta, 'profile_long_unique', w['long_unique'], 4, False, 0)
        output, _ = sample.communicate(timeout=30)
        dump(ROOT / 'data/profiler_status.json', {'returncode': sample.returncode,
                                                  'output': output.decode(errors='replace')})
    # Capacity and KV precision are independent of weight precision.
    for kv in ('f16', 'q8_0'):
        for ctx in (4096, 8192, 16384):
            with server('q4_k_m', 4, 'capacity_%s_%d' % (kv, ctx), ctx=ctx, kv=kv) as meta:
                warmup()
                with Monitor(meta['pid']) as mon:
                    time.sleep(2)
                    slots = api('/slots')
                dump(ROOT / 'results' / ('capacity_%s_%d.json' % (kv, ctx)),
                     {'kv_precision': kv, 'ctx_total': ctx, 'server': meta,
                      'slots': slots, 'monitor': mon.result(),
                      'long_request_probe': stream_request(dict(prompt=w['long_unique'][0],
                          n_predict=64, ignore_eos=True, temperature=0, cache_prompt=False))
                          if ctx == 4096 else None})
    for rep in range(1, 4):
        with server('q4_k_m', 4, 'kv_q8_r%d' % rep, kv='q8_0') as meta:
            warmup()
            run_cell(meta, 'kv_q8_long_unique', w['long_unique'], 4, False, rep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pilot', 'study', 'quality', 'extras'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--requests', type=int, default=12)
    args = parser.parse_args()
    if not 2 <= args.requests <= 12:
        parser.error('--requests must be between 2 and 12')
    if args.mode == 'pilot':
        pilot()
    elif args.mode == 'study':
        study(args.repeats, args.requests)
    elif args.mode == 'quality':
        quality()
    else:
        extras()


if __name__ == '__main__':
    main()
