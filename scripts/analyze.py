#!/usr/bin/env python3
"""Regenerate CSV summaries, publication figures and the report from raw JSON."""
import collections
import csv
import datetime
import html
import json
import math
import os
import re
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, Image, PageBreak, KeepTogether)

sys.path.insert(0, str(ROOT / 'scripts'))
from study import percentile

OUT = ROOT / 'output'
FIG = OUT / 'figures'
PRETTY = {'fp16': 'FP16', 'q8_0': 'Q8_0', 'q4_k_m': 'Q4_K_M'}
COLORS = ['#718096', '#257c9c', '#c36632', '#5965a8']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.facecolor': 'white',
                     'savefig.facecolor': 'white', 'axes.grid': True,
                     'grid.alpha': .18, 'axes.axisbelow': True})


def load():
    runs = []
    for p in sorted((ROOT / 'results').glob('*.json')):
        r = json.loads(p.read_text())
        if 'summary' in r and not r['label'].startswith(('pilot_', 'profile_')):
            r['source'] = str(p.relative_to(ROOT))
            runs.append(r)
    return runs


def aggregate(runs):
    groups = collections.defaultdict(list)
    for r in runs:
        groups[(r['label'], r['concurrency'])].append(r)
    stats = {}
    for key, group in groups.items():
        s = {'label': key[0], 'concurrency': key[1], 'repeats': len(group),
             'requests': sum(len(r['requests']) for r in group),
             'failures': sum(r['summary']['failures'] for r in group)}
        for metric in ['output_tps', 'ttft_median_ms', 'latency_median_ms',
                       'tpot_median_ms', 'peak_rss_mib', 'mean_prompt_evaluated_tokens',
                       'mean_reused_prompt_tokens']:
            vals = [r['summary'][metric] for r in group if r['summary'].get(metric) is not None]
            s[metric] = statistics.mean(vals) if vals else None
            s[metric + '_sd'] = statistics.stdev(vals) if len(vals) > 1 else 0
        rows = [row for r in group for row in r['requests'] if row['ok']]
        s['ttft_p95_pooled_ms'] = percentile([r['ttft_s'] * 1000 for r in rows], .95)
        s['latency_p95_pooled_ms'] = percentile([r['latency_s'] * 1000 for r in rows], .95)
        s['sources'] = [r['source'] for r in group]
        s['engine_prompt_mean_ms'] = statistics.mean(r['final']['timings']['prompt_ms'] for r in rows)
        s['engine_decode_mean_ms'] = statistics.mean(r['final']['timings']['predicted_ms'] for r in rows)
        for counter in ('Swapins', 'Swapouts'):
            vals, rates = [], []
            for r in group:
                before = r['monitor']['vm_before'].get('output', '')
                after = r['monitor']['vm_after'].get('output', '')
                a = re.search(r'^%s:\s+(\d+)' % counter, before, re.M)
                b = re.search(r'^%s:\s+(\d+)' % counter, after, re.M)
                page = re.search(r'page size of (\d+) bytes', before)
                if a and b and page:
                    mib = (int(b[1]) - int(a[1])) * int(page[1]) / 2**20
                    vals.append(mib)
                    rates.append(mib / r['summary']['wall_s'])
            s[counter.lower() + '_mib_mean'] = statistics.mean(vals) if vals else None
            s[counter.lower() + '_mib_per_s_mean'] = statistics.mean(rates) if rates else None
        stats[key] = s
    return stats


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / (name + '.png'), dpi=180)
    fig.savefig(FIG / (name + '.svg'))
    plt.close(fig)


def capacity_evidence():
    records = []
    for p in sorted((ROOT / 'results').glob('capacity_*.json')):
        r = json.loads(p.read_text())
        text = (ROOT / r['server']['log']).read_text()
        match = re.search(r'KV buffer size =\s*([\d.]+) MiB', text)
        if not match:
            raise RuntimeError('Missing engine KV allocation: ' + str(p))
        expected = 2 * 28 * 2 * 128 * (2 if r['kv_precision'] == 'f16' else 34/32) * r['ctx_total'] / 2**20
        observed = float(match[1])
        if abs(observed - expected) > .02:
            raise RuntimeError('KV allocation disagrees with formula: ' + str(p))
        records.append({'precision': r['kv_precision'], 'ctx_total': r['ctx_total'],
                        'expected_mib': expected, 'observed_mib': observed,
                        'log': r['server']['log'], 'probe': r.get('long_request_probe')})
    (OUT / 'capacity_validation.json').write_text(json.dumps(records, indent=2) + '\n')
    return records


def figures(stats):
    def get(label, c=1):
        return stats[(label, c)]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5))
    for ax, workload in zip(axes, ['short_unique', 'long_unique']):
        vals = [get(q + '_p1_' + workload) for q in PRETTY]
        ax.bar(list(PRETTY.values()), [s['output_tps'] for s in vals], color=COLORS[:3],
               yerr=[s['output_tps_sd'] for s in vals], capsize=4)
        ax.set(title='%s-token input, 64-token output' % (128 if workload == 'short_unique' else 1024),
               ylabel='Aggregate output tokens / second')
        ax.set_ylim(bottom=0)
    savefig(fig, '01_quantisation')

    manifest = json.loads((ROOT / 'data/model_manifest.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4))
    sizes = [manifest['qwen2.5-1.5b-instruct-' + q + '.gguf']['size'] / 2**30 for q in PRETTY]
    axes[0].bar(list(PRETTY.values()), sizes, color=COLORS[:3])
    axes[0].set(ylabel='GGUF file size (GiB)', title='Weights on disk')
    vals = [get(q + '_p1_long_unique') for q in PRETTY]
    axes[1].bar(list(PRETTY.values()), [s['peak_rss_mib'] / 1024 for s in vals], color=COLORS[:3],
                yerr=[s['peak_rss_mib_sd'] / 1024 for s in vals], capsize=4)
    axes[1].set(ylabel='Mean of per-run peak RSS (GiB)', title='Observed process residency')
    savefig(fig, '02_memory')

    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    x = np.arange(3)
    for offset, counter, color in [(-.18, 'swapins', COLORS[1]), (.18, 'swapouts', COLORS[2])]:
        vals = [get(q + '_p1_long_unique')[counter + '_mib_mean'] / 1024 for q in PRETTY]
        ax.bar(x + offset, vals, width=.36, label=counter, color=color)
    ax.set_xticks(x, list(PRETTY.values()))
    ax.set(ylabel='Mean logical paging volume per run (GiB)',
           title='System-wide paging during long-input runs')
    ax.legend()
    savefig(fig, '07_paging')

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5))
    for col, workload in enumerate(['short_unique', 'long_unique']):
        for color, slots in zip(COLORS[1:3], [1, 4]):
            vals = [get('q4_k_m_p%d_%s' % (slots, workload), c) for c in (1, 2, 4)]
            label = '1 server slot (queued)' if slots == 1 else '4 slots + continuous batching'
            axes[0, col].errorbar([1, 2, 4], [s['output_tps'] for s in vals],
                                  yerr=[s['output_tps_sd'] for s in vals],
                                  marker='o', capsize=4, color=color, label=label)
            axes[1, col].plot([1, 2, 4], [s['tpot_median_ms'] for s in vals],
                               marker='o', color=color, label=label)
        axes[0, col].set(title='Short inputs' if col == 0 else 'Long inputs',
                        ylabel='Output tokens / second', ylim=(0, None))
        axes[1, col].set(xlabel='Concurrent clients', ylabel='Mean median TPOT (milliseconds)', ylim=(0, None))
        for ax in axes[:, col]:
            ax.set_xticks([1, 2, 4])
        axes[0, col].legend(fontsize=8)
    savefig(fig, '03_batching')

    names = ['short_unique', 'short_shared', 'long_unique', 'long_shared']
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    x = np.arange(4)
    for offset, enabled, color in [(-.18, 'off', COLORS[0]), (.18, 'on', COLORS[1])]:
        vals = [get('cache_%s_%s' % (enabled, name)) for name in names]
        axes[0].bar(x + offset, [s['ttft_median_ms'] for s in vals], width=.36,
                    yerr=[s['ttft_median_ms_sd'] for s in vals], capsize=3,
                    color=color, label='Reuse ' + enabled)
        axes[1].bar(x + offset, [s['mean_reused_prompt_tokens'] for s in vals],
                    width=.36, color=color, label='Reuse ' + enabled)
    labels = ['Short\nunique', 'Short\nshared', 'Long\nunique', 'Long\nshared']
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.legend(fontsize=8)
    axes[0].set(ylabel='Mean median TTFT (milliseconds)', title='What the user waits for')
    axes[1].set(ylabel='Mean reused prompt tokens', title='Verified reuse from timings.cache_n')
    savefig(fig, '04_cache_reuse')

    base = get('cache_off_long_shared')
    cache = get('cache_on_long_shared')
    combined = get('combined_long_shared', 4)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5))
    labels = ['1 slot\nreuse off', '1 slot\nreuse on', '4 slots\nreuse on']
    vals = [base, cache, combined]
    for ax, metric, title in [(axes[0], 'output_tps', 'Output tokens / second'),
                              (axes[1], 'ttft_median_ms', 'Mean median TTFT (ms)')]:
        ax.bar(labels, [s[metric] for s in vals], yerr=[s[metric + '_sd'] for s in vals],
               capsize=4, color=COLORS[:3])
        ax.set(ylabel=title, ylim=(0, None))
    savefig(fig, '05_combined')

    capacities = [json.loads(p.read_text()) for p in sorted((ROOT / 'results').glob('capacity_*.json'))]
    if capacities:
        evidence = capacity_evidence()
        fig, ax = plt.subplots(figsize=(9.5, 3.5))
        for color, (kv, bytes_per) in zip(COLORS[1:3], [('f16', 2), ('q8_0', 34/32)]):
            rows = sorted((r for r in capacities if r['kv_precision'] == kv), key=lambda r: r['ctx_total'])
            ax.plot([r['ctx_total'] for r in rows],
                    [2*28*2*128*bytes_per*r['ctx_total']/2**20 for r in rows],
                    linestyle='--', color=color, label=kv + ' KV')
            measured = sorted((r for r in evidence if r['precision'] == kv), key=lambda r: r['ctx_total'])
            ax.scatter([r['ctx_total'] for r in measured], [r['observed_mib'] for r in measured], color=color)
        ax.set(xlabel='Total context-token capacity across 4 slots', ylabel='KV buffer (MiB)',
               title='Dashed lines: formula; markers: engine allocations', ylim=(0, None))
        ax.legend()
        savefig(fig, '06_kv_budget')


def write_csv(stats, runs):
    rows = list(stats.values())
    fields = [k for k in rows[0] if k != 'sources']
    with (OUT / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r.get(k) for k in fields} for r in rows)
    with (OUT / 'runs.csv').open('w', newline='') as f:
        fields = ['label', 'concurrency', 'repeat', 'input_tokens', 'n_requests', 'cache_prompt'] + list(runs[0]['summary'])
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            w.writerow(dict({k: r[k] for k in fields if k in r}, **r['summary']))
    with (OUT / 'requests.csv').open('w', newline='') as f:
        fields = ['label', 'concurrency', 'repeat', 'index', 'ok', 'ttft_s', 'latency_s',
                  'tpot_s', 'output_tokens', 'cache_n', 'prompt_n', 'error']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            for i, row in enumerate(r['requests']):
                w.writerow(dict(label=r['label'], concurrency=r['concurrency'], repeat=r['repeat'], index=i,
                                **{k: row.get(k) for k in ['ok', 'ttft_s', 'latency_s', 'tpot_s', 'output_tokens', 'error']},
                                cache_n=row.get('final', {}).get('timings', {}).get('cache_n'),
                                prompt_n=row.get('final', {}).get('timings', {}).get('prompt_n')))
    (OUT / 'summary.json').write_text(json.dumps(list(stats.values()), indent=2) + '\n')


def audit(runs):
    errors = []
    for r in runs:
        if r['summary']['failures']:
            errors.append(r['source'] + ': failures')
        for row in r['requests']:
            if not row['ok']:
                continue
            if row['output_tokens'] != 64 or len(row['token_ids']) != 64:
                errors.append(r['source'] + ': output mismatch')
            if row['final'].get('truncated'):
                errors.append(r['source'] + ': truncated')
            if not r['cache_prompt'] and row['final']['timings'].get('cache_n', 0) != 0:
                errors.append(r['source'] + ': unexpected cache reuse')
    result = {'performance_runs': len(runs), 'requests': sum(len(r['requests']) for r in runs),
              'output_tokens': sum(row.get('output_tokens', 0) for r in runs for row in r['requests']),
              'errors': errors}
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    if errors:
        raise RuntimeError(str(errors[:10]))
    return result


def report(stats, runs, checked):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle', fontName='Helvetica-Bold', fontSize=25,
                              leading=29, textColor=colors.HexColor('#183747'), spaceAfter=15))
    styles['Normal'].fontSize = 10
    styles['Normal'].leading = 14
    styles['Normal'].spaceAfter = 8
    styles['Heading1'].textColor = colors.HexColor('#183747')
    styles['Heading1'].fontSize = 18
    styles['Heading1'].leading = 22
    styles['Heading2'].fontSize = 12
    styles['Heading2'].leading = 16
    styles.add(ParagraphStyle(name='Caption', fontSize=8, leading=11, textColor=colors.HexColor('#53616a'), spaceAfter=10))
    story = []
    def p(text, style='Normal'):
        story.append(Paragraph(text, styles[style]))
    def title(text):
        p(text, 'Heading1')
    def table(rows, widths=None):
        cells = [[Paragraph(html.escape(str(c)), styles['Caption']) for c in row] for row in rows]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#edf2f5')),
                              ('LINEBELOW', (0, 0), (-1, 0), .7, colors.HexColor('#94a4ac')),
                              ('LINEBELOW', (0, 1), (-1, -1), .3, colors.HexColor('#d7dfe3')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('LEFTPADDING', (0, 0), (-1, -1), 7),
                              ('RIGHTPADDING', (0, 0), (-1, -1), 7),
                              ('TOPPADDING', (0, 0), (-1, -1), 6)]))
        story.append(t)
        story.append(Spacer(1, 10))
    def fig(name, height=2.35):
        image = Image(str(FIG / (name + '.png')))
        width = 7 * inch
        aspect = image.imageHeight / image.imageWidth
        image.drawWidth = width
        image.drawHeight = width * aspect
        image.hAlign = 'LEFT'
        story.append(image)
        story.append(Spacer(1, 7))
    def g(label, c=1):
        return stats[(label, c)]
    def number(s, metric='output_tps'):
        return '%.2f +/- %.2f' % (s[metric], s[metric + '_sd'])

    short_ratio = g('q4_k_m_p1_short_unique')['output_tps'] / g('fp16_p1_short_unique')['output_tps']
    long_ratio = g('q4_k_m_p1_long_unique')['output_tps'] / g('fp16_p1_long_unique')['output_tps']
    batch_ratio = g('q4_k_m_p4_short_unique', 4)['output_tps'] / g('q4_k_m_p1_short_unique', 4)['output_tps']
    cache_ratio = g('cache_off_long_shared')['ttft_median_ms'] / g('cache_on_long_shared')['ttft_median_ms']
    combined_ratio = g('combined_long_shared', 4)['output_tps'] / g('cache_off_long_shared')['output_tps']
    total = checked['requests']
    p('High Performance LLM<br/>Inference and Serving', 'ReportTitle')
    p('Quantisation, continuous batching and prefix reuse on an 8 GB Apple M1 MacBook Air', 'Heading2')
    p('HPC Capstone Project 2 | Measurements collected 1 December 2026 | Cloud spending: zero')
    title('Objective and findings')
    p('Determine how weight precision, request concurrency and prompt reuse change latency, throughput and memory requirements under a fixed local hardware budget. The study uses the publisher-provided Qwen2.5-1.5B-Instruct GGUF files and the same native llama.cpp Metal engine throughout.')
    table([['Isolated comparison', 'Measured result'],
           ['Q4 vs FP16, 1 client, short / long input', '%.2fx / %.2fx output throughput' % (short_ratio, long_ratio)],
           ['4 server slots vs 1 slot, 4 clients, short input', '%.2fx output throughput' % batch_ratio],
           ['Prefix reuse, 1 client, long shared input', '%.2fx off/on median TTFT ratio' % cache_ratio],
           ['4 slots with reuse vs 1 slot without reuse, matched long shared inputs', '%.2fx output throughput' % combined_ratio]], [245, 259])
    p('Ratios describe these measured workloads, not universal speedups. Throughput is generated output tokens divided by the full timed workload duration, including prompt processing and request queueing.')
    p('%d performance runs, %d requests and %d generated output tokens passed the measurement audit.' %
      (checked['performance_runs'], total, checked['output_tokens']))
    title('Hardware and implementation')
    table([['Component', 'Configuration'], ['Machine', 'MacBookAir10,1; Apple M1; 8 GB unified memory'],
           ['CPU / GPU', '8 CPU cores (4 performance + 4 efficiency); 7 GPU cores'],
           ['Software', 'macOS 27.2.1; native ARM Python 3.9.6; llama.cpp b12893'],
           ['Engine revision', '103b19e9ffff215509c9066a128dfea86cf68069'],
           ['Model revision', '91cad51170dc346986eccefdc2dd33a9da36ead9'],
           ['Fixed settings', '4 CPU threads; 512 batch; 128 microbatch; Flash Attention on; GPU layers 99; total context 8192; FP16 KV unless stated']], [115, 389])
    story.append(PageBreak())

    title('Experimental design and measurement')
    p('A Python client drives a localhost HTTP API using closed-loop concurrency: each worker sends its next request after its preceding request completes. Concurrency is the number of outstanding clients, not a fixed arrival rate. Results do not establish open-loop production capacity or an SLO.')
    table([['Study', 'Controlled comparison'],
           ['Weight precision', 'FP16, Q8_0 and Q4_K_M; 1 server slot and 1 client; 128- and 1024-token independent inputs'],
           ['Batching', 'Q4_K_M; 1 vs 4 server slots; 1, 2 and 4 clients; reuse disabled; identical total KV token budget'],
           ['Prefix reuse', 'Q4_K_M; 1 slot/client; reuse on vs off; 128/1024 tokens, unique/shared inputs; matched priming'],
           ['Combined configuration', 'Q4_K_M; 4 slots/clients; long shared inputs; every slot primed before timing'],
           ['KV memory extension', 'FP16 vs Q8_0 KV; context capacities 4096/8192/16384; separate timing comparison'],
           ['Quality sanity check', '40 exact-match tasks per weight precision; chat template; natural stopping']], [112, 392])
    p('Performance inputs are deterministic synthetic token sequences. Each measured performance response is forced to 64 generated tokens, including after EOS, to avoid shorter answers inflating throughput. These sequences test the serving engine; quality is tested separately with natural language prompts and natural stopping.')
    p('Each core cell has 12 requests and three repetitions (36 requests). Cache and combined cells exclude the exact priming request, leaving 11 requests per repetition (33 total). Configurations and workload cells are shuffled using recorded seeds. Warmup, model startup, tokenisation and cache priming are outside timed intervals. Performance runs use fresh server processes between configurations; result files preserve commands and logs.')
    p('TTFT is elapsed time from sending a request to receiving its first generated token ID. TPOT is the interval between first and last generated token divided by the number of subsequent tokens. SSE chunks are not assumed to equal tokens. Latency ends at the final stream event. Tables report means across repetition medians; throughput error bars show sample standard deviation across three runs, not confidence intervals. Pooled p95 values in summary.csv are exploratory because sample counts are small.')
    p('The standard/default Metal engine is retained. The queued one-slot baseline is an explicit serving configuration, not a CPU-only or artificially unoptimised model. The four-slot, single-client results provide a stronger baseline check.')
    title('Evidence and profiling')
    p('Every request retains generated token IDs, arrival offsets and server prefill/decode timings. Process RSS and system VM/swap snapshots are sampled separately. A separate macOS sample trace profiles CPU stacks; its run is excluded from headline performance. Backend logs confirm all 29 layers offloaded to Metal. Full Xcode/Instruments and GPU performance counters were unavailable, so compute- versus memory-bound explanations remain hypotheses rather than measured roofline positions.')
    sample = (ROOT / 'logs/cpu_sample.txt').read_text()
    main_samples = re.search(r'(\d+) Thread_\d+.*com\.apple\.main-thread', sample)
    wait_samples = re.search(r'(\d+) -\[_MTLCommandBuffer waitUntilCompleted\]', sample)
    if main_samples and wait_samples:
        p('In the separate trace, %s of %s main-thread stack samples include Metal command-buffer completion waits. This locates waiting on submitted backend work; it is not a measurement of GPU occupancy or memory bandwidth.' %
          (wait_samples[1], main_samples[1]))
    story.append(PageBreak())

    title('Weight quantisation')
    fig('01_quantisation')
    rows = [['Precision', 'File GiB', 'Short output tok/s', 'Long output tok/s']]
    manifest = json.loads((ROOT / 'data/model_manifest.json').read_text())
    for q in PRETTY:
        size = manifest['qwen2.5-1.5b-instruct-' + q + '.gguf']['size'] / 2**30
        rows.append([PRETTY[q], '%.3f' % size, number(g(q + '_p1_short_unique')), number(g(q + '_p1_long_unique'))])
    table(rows, [70, 75, 179, 180])
    p('Q4_K_M reduces the GGUF file size by %.1f%% relative to FP16. Q4_K_M and Q8_0 are mixed representations with metadata and block overhead; their labels do not imply exactly four or eight bits for every stored parameter.' %
      (100 * (1 - manifest['qwen2.5-1.5b-instruct-q4_k_m.gguf']['size'] / manifest['qwen2.5-1.5b-instruct-fp16.gguf']['size'])))
    p('The expected mechanism is reduced weight traffic and a smaller resident working set. A smaller file does not guarantee proportional speedup: quantised kernel cost, dequantisation, prefill work, KV traffic and system memory pressure still contribute. Short and long inputs expose different mixtures of those costs.')
    p('The precision speedup is an end-to-end result on this shared 8 GB machine. It includes the effects of working-set size and system paging, as well as arithmetic kernels. The following memory evidence is needed to interpret it.')
    story.append(PageBreak())

    title('Memory footprint and active paging')
    fig('02_memory')
    p('RSS is sampled process residency, not a measurement of unique physical GPU allocation. Apple unified memory, mapped model pages, compression and other applications prevent adding RSS and Metal buffer sizes as if they were disjoint allocations. A lower RSS need not imply a smaller model or lower memory demand.')
    fig('07_paging')
    rows = [['Long-input precision', 'Swap-in MiB/run', 'Swap-out MiB/run']]
    for q in PRETTY:
        s = g(q + '_p1_long_unique')
        rows.append([PRETTY[q], '%.1f' % s['swapins_mib_mean'], '%.1f' % s['swapouts_mib_mean']])
    table(rows, [180, 162, 162])
    p('Paging values are differences between before/after system VM counters multiplied by the reported page size. The bracket includes resource-snapshot overhead. Values describe logical page volume, not compressed physical disk bytes, and cannot attribute activity to a specific process. Existing swap allocation is not itself active paging; these counter deltas show activity during the bracket.')
    p('The system was not an isolated benchmark host. Precision results therefore support a practical conclusion about this laptop under the recorded conditions; they do not isolate a quantised-kernel speedup from memory-pressure effects. Run-to-run variation and the raw VM snapshots remain part of the evidence.')
    story.append(PageBreak())

    title('Batching and concurrent users')
    fig('03_batching')
    rows = [['Input', 'Clients', '1 slot tok/s', '4 slots tok/s', '1 slot TTFT ms', '4 slots TTFT ms']]
    for name, label in [('short_unique', '128 tokens'), ('long_unique', '1024 tokens')]:
        for c in (1, 2, 4):
            a, b = g('q4_k_m_p1_' + name, c), g('q4_k_m_p4_' + name, c)
            rows.append([label, c, '%.2f' % a['output_tps'], '%.2f' % b['output_tps'],
                         '%.1f' % a['ttft_median_ms'], '%.1f' % b['ttft_median_ms']])
    table(rows, [80, 45, 85, 85, 105, 104])
    p('One server slot serialises outstanding requests; four slots allow the engine to batch active sequences. This compares admission and continuous batching together; it does not isolate the continuous-batching scheduling algorithm from every other slot-count effect. No manual microbatch sweep is included.')
    p('Read throughput and per-user latency together. Shared weight reads can increase aggregate capacity, while longer decode steps, prompt processing and queueing affect individual requests. Long-input throughput includes the additional prefill work; it is not a pure decode-kernel throughput measurement.')
    p('Increasing concurrent clients on one GPU is a serving load test. It is not a multi-device strong- or weak-scaling experiment. We therefore do not divide this throughput ratio by the client count and call it hardware parallel efficiency.')
    story.append(PageBreak())

    title('Prefix reuse across workloads')
    fig('04_cache_reuse')
    rows = [['Workload', 'Reuse off TTFT ms', 'Reuse on TTFT ms', 'Reused tokens']]
    for name in ['short_unique', 'short_shared', 'long_unique', 'long_shared']:
        a, b = g('cache_off_' + name), g('cache_on_' + name)
        rows.append([name.replace('_', ' '), '%.1f' % a['ttft_median_ms'], '%.1f' % b['ttft_median_ms'], '%.1f' % b['mean_reused_prompt_tokens']])
    table(rows, [130, 130, 130, 114])
    p('Shared prompts contain a fixed prefix of 64 tokens for short inputs and 960 tokens for long inputs, followed by a distinct 64-token suffix. Unique prompts may still share a few initial tokens. Before each measured cell, slot zero is primed identically. The exact primed prompt is excluded from measurement. Reuse is controlled with cache_prompt and verified with timings.cache_n.')
    p('This is llama.cpp in-slot KV reuse. It neither stores final answers nor reproduces LMCache CPU/GPU offloading. A hit saves prompt computation; it does not eliminate autoregressive decoding. The multi-slot experiment primes all four slots, and does not claim that one physical prefix allocation is shared across slots.')
    a, b = g('cache_off_long_shared'), g('cache_on_long_shared')
    p('For long shared inputs, the off/on TTFT ratio is %.2fx, while output throughput increases %.2fx (%.2f to %.2f tokens/s). TTFT and total serving capacity improve by different factors because the remaining decode work is still required.' %
      (a['ttft_median_ms']/b['ttft_median_ms'], b['output_tps']/a['output_tps'], a['output_tps'], b['output_tps']))
    story.append(PageBreak())
    title('Combined configuration and quality check')
    fig('05_combined')
    p('The combined comparison uses the same 11 long shared prompts and Q4_K_M weights. Its sequential reference has one slot, one client and reuse disabled. The combined configuration has four slots, four clients and warm prefix reuse. The combined ratio is an end-to-end result; individual contributions are assessed in the isolated studies.')
    table([['Matched long shared workload', 'Output tok/s', 'Median TTFT ms'],
           ['1 slot / 1 client / reuse off', number(g('cache_off_long_shared')), '%.1f' % g('cache_off_long_shared')['ttft_median_ms']],
           ['1 slot / 1 client / reuse on', number(g('cache_on_long_shared')), '%.1f' % g('cache_on_long_shared')['ttft_median_ms']],
           ['4 slots / 4 clients / reuse on', number(g('combined_long_shared', 4)), '%.1f' % g('combined_long_shared', 4)['ttft_median_ms']]], [220, 145, 139])
    title('Quality sanity check')
    rows = [['Weight precision', 'Exact matches / 40', 'Arithmetic / factual / extraction']]
    for q in PRETTY:
        r = json.loads((ROOT / 'results' / ('quality_' + q + '.json')).read_text())
        cats = [sum(t['correct'] for t in r['tasks'] if t['category'] == c) for c in ['arithmetic', 'factual', 'extraction']]
        rows.append([PRETTY[q], '%d / %d' % (r['correct'], r['total']), '%d/24; %d/8; %d/8' % tuple(cats)])
    table(rows, [135, 145, 224])
    p('Forty deterministic chat tasks use greedy decoding and natural stopping. Strict case-insensitive exact match flags formatting differences as failures. This small, easy suite checks obvious regressions; it cannot establish broad quality equivalence. It covers weight precision with FP16 KV and one client, not every batching/cache/KV-precision combination. All prompts and responses are retained.')
    story.append(PageBreak())

    title('Memory model and KV precision')
    p('The GGUF metadata gives 28 layers, 12 query heads, 2 KV heads and a hidden dimension of 1536, so head dimension = 128. For this standard attention architecture, KV payload per stored token is:')
    p('<b>2 x layers x KV heads x head dimension x bytes per element</b><br/>FP16: 2 x 28 x 2 x 128 x 2 = 28,672 bytes = 28 KiB per token.')
    p('At a total capacity of 8192 tokens this is 224 MiB of KV payload; 16384 tokens require 448 MiB, before buffers and alignment. With four non-unified slots the per-slot limits are 2048 and 4096 respectively. A 1024-token input plus 64 generated tokens needs at least 1088 context positions, so a four-slot configuration with only 4096 total positions cannot accept it unchanged.')
    if (FIG / '06_kv_budget.png').exists():
        fig('06_kv_budget')
    p('Q8_0 stores blocks of 32 values with a two-byte scale: 34/32 bytes per value, so ideal KV payload is about 53.1% of FP16. All six engine KV-buffer allocations match the formula. These are engine allocation sizes, not unique physical process memory.')
    evidence = capacity_evidence()
    table([['Total positions', 'Positions per slot', 'FP16 KV MiB', 'Q8 KV MiB']] +
          [[ctx, ctx // 4] + ['%.2f' % next(r['observed_mib'] for r in evidence if r['precision'] == kv and r['ctx_total'] == ctx)
                              for kv in ('f16', 'q8_0')] for ctx in (4096, 8192, 16384)], [126, 126, 126, 126])
    p('At 4096 total positions, both KV formats returned HTTP 400 for the 1024-token input: the per-slot context was only 1024, leaving no generation space. These intentional capacity rejections are separate from the successful timed performance requests. Q8 also allocates a 2.19 MiB rotation buffer at the tested four-slot setup, beyond the reported KV payload.')
    kv = stats.get(('kv_q8_long_unique', 4))
    if kv:
        ref = g('q4_k_m_p4_long_unique', 4)
        table([['Long input / 4 clients', 'Output tok/s', 'Median TTFT ms'],
               ['FP16 KV', number(ref), '%.1f' % ref['ttft_median_ms']],
               ['Q8_0 KV', number(kv), '%.1f' % kv['ttft_median_ms']]], [180, 160, 164])
        p('KV quantisation changes cache memory and attention kernels, while weight precision remains Q4_K_M. This extension was run after the core study, so its performance comparison has additional ordering and thermal confounding; it is exploratory.')
    story.append(PageBreak())

    title('Limitations and interpretation')
    for text in [
        'One 8 GB fanless laptop and one model were tested. Findings may change with larger models, architectures, kernels or hardware. No CUDA, multi-GPU, MPI or cloud scaling result is claimed.',
        'The machine is also the working computer. Existing swap allocation differs from active paging; compare the saved VM counters. Background applications, compression, filesystem cache and thermals affect results. Configuration order was shuffled but not fully counterbalanced; ordering and time-dependent effects remain possible.',
        'There are only three repetitions and 33 or 36 requests per cell. SD describes observed run-to-run variation; small-sample p95 values should not be used as production service guarantees.',
        'Synthetic performance prompts give exact length and reuse controls but do not represent all chat traffic. Forced 64-token generation is a performance control, not a production generation policy.',
        'Prefix results measure warm reuse. Cold starts, cache eviction under a large prefix population, external KV offloading and cache-aware distributed routing remain untested.',
        'CPU stack sampling and engine timings identify where time is spent at a coarse level. Without GPU counter traces or measured sustainable memory bandwidth, memory-bound explanations are plausible mechanisms rather than direct microarchitectural proof.'
    ]:
        p(text)
    title('Conclusions and next approaches')
    fastest_short = max(PRETTY, key=lambda q: g(q + '_p1_short_unique')['output_tps'])
    fastest_long = max(PRETTY, key=lambda q: g(q + '_p1_long_unique')['output_tps'])
    p('Among the tested weight formats, %s has the highest mean short-input throughput and %s has the highest mean long-input throughput. At four clients with short inputs, four-slot serving achieves %.2fx the throughput of the one-slot queue. Warm long-prefix reuse changes median first-token delay by an off/on ratio of %.2fx; the combined shared-input configuration achieves %.2fx the output throughput of the matched sequential reference.' %
      (PRETTY[fastest_short], PRETTY[fastest_long], batch_ratio, cache_ratio, combined_ratio))
    p('Choose a configuration for a defined workload rather than maximising one headline number. Use the precision comparison to trade memory and speed against observed answer quality; use the concurrency curves to trade total serving capacity against user latency; use prefix reuse where measured common context justifies it.')
    p('The next controlled approaches would be a batch/microbatch sweep, a larger prefix working set that forces eviction, and a separate open-loop request-rate sweep with an explicit latency target. A rented NVIDIA GPU would be useful for reproducing vLLM/LMCache offloading and collecting Nsight traces, but it is not needed to reproduce this local study.')
    title('Reproducibility and source references')
    p('scripts/setup.py downloads pinned artifacts and validates SHA-256 hashes. scripts/study.py generates raw experiments; scripts/analyze.py regenerates figures, CSVs and this report. The README documents commands, resuming and interpretation. Raw results/*.json and logs/*.log are retained. output/audit.json records the measurement checks.')
    refs = [
        'Course project selection and requirements; HPC Capstone Submission and Evaluation Guidelines (local course documents).',
        'Course Week 13 inference.pdf and inference_code/README.md; Week 12 performance_scaling.pdf; profiling lecture.',
        'Qwen publisher model files: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/' + '91cad51170dc346986eccefdc2dd33a9da36ead9',
        'Pinned llama.cpp engine and server API: https://github.com/ggml-org/llama.cpp/tree/103b19e9ffff215509c9066a128dfea86cf68069',
        'Apple sampling profiler: local sample(1) manual; full Instruments GPU traces were unavailable.'
    ]
    for text in refs:
        p(html.escape(text), 'Caption')
    p('Implementation assistance: Codex helped construct the benchmark and analysis code. All performance and quality results come from the saved local runs. The presenter should review the scripts and be able to explain the controls and limitations.', 'Caption')

    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#667780'))
        canvas.drawString(45, 25, 'HPC Capstone | Qwen2.5-1.5B on Apple M1 | 1 December 2026')
        canvas.drawRightString(567, 25, str(doc.page))
    doc = SimpleDocTemplate(str(OUT / 'HPC_LLM_Inference_Report.pdf'), pagesize=(612, 792),
                            rightMargin=45, leftMargin=45, topMargin=40, bottomMargin=42,
                            title='High Performance LLM Inference and Serving',
                            author='HPC Capstone Project')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    runs = load()
    stats = aggregate(runs)
    if not runs:
        raise SystemExit('No completed study runs found')
    missing = []
    for q in PRETTY:
        for workload in ['short_unique', 'long_unique']:
            if (q + '_p1_' + workload, 1) not in stats:
                missing.append((q, workload))
        if not (ROOT / 'results' / ('quality_' + q + '.json')).exists():
            missing.append(('quality', q))
    expected = []
    for slots in (1, 4):
        for workload in ('short_unique', 'long_unique'):
            expected.extend(('q4_k_m_p%d_%s' % (slots, workload), c) for c in (1, 2, 4))
    expected.extend(('cache_%s_%s' % (enabled, workload), 1)
                    for enabled in ('on', 'off')
                    for workload in ('short_unique', 'short_shared', 'long_unique', 'long_shared'))
    expected.extend([('combined_long_shared', 4), ('kv_q8_long_unique', 4)])
    missing.extend(key for key in expected if key not in stats)
    if len(list((ROOT / 'results').glob('capacity_*.json'))) != 6:
        missing.append('six capacity configurations')
    if not (ROOT / 'data/profiler_status.json').exists():
        missing.append('profiler run')
    if missing or any(s['repeats'] != 3 for s in stats.values()):
        raise SystemExit('Study is incomplete; do not publish partial report: ' + str(missing))
    checked = audit(runs)
    write_csv(stats, runs)
    figures(stats)
    report(stats, runs, checked)
    print('Generated report, seven figures and CSV summaries:', checked)


if __name__ == '__main__':
    main()
