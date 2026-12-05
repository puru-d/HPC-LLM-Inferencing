#!/usr/bin/env python3
"""Audit four saved runs and build one consolidated Mac/Windows report and figures."""
import csv
import html
import json
import os
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
import stepwise_report as analysis
from evidence import load, sha256, text_sha256, stage_directory, amdahl
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak
from pypdf import PdfReader

POINTERS = {'Mac': ('latest.json', 'latest-slot-sweep.json'),
            'Windows': ('latest-windows.json', 'latest-windows-slot-sweep.json')}
NAMES = analysis.NAMES
COLORS = {'Mac': '#247c9b', 'Windows': '#c26230'}


def experiment(run, name):
    return next(e for e in run['experiments'] if e['name'] == name)


def csv_file(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_runs():
    platforms, audits = {}, {}
    for platform, pointers in POINTERS.items():
        runs = []
        for pointer in pointers:
            directory = ROOT / load(ROOT / 'experiments' / pointer)['run_directory']
            run = load(directory / 'run.json')
            _, checked = analysis.write_analysis(directory, run)
            audits[run['run_id']] = checked
            run['_directory'] = directory
            runs.append(run)
        main, sweep = runs
        if [e['name'] for e in main['experiments']] != ['quantization', 'batching', 'cache']:
            raise ValueError('Expected a complete main experiment sequence')
        stages = experiment(sweep, 'batching')['stages']
        if [s['config']['slots'] for s in stages] != [1, 2, 4]:
            raise ValueError('Expected the declared one/two/four-slot follow-up')
        if any(s['config']['precision'] != 'q4_k_m' or s['config']['cache_prompt'] for s in stages):
            raise ValueError('Slot sweep must fix Q4_K_M and reuse off')
        for field in ['fixed', 'workloads_sha256', 'quality_tasks_sha256', 'repeats', 'requests', 'output_tokens']:
            if main['protocol'][field] != sweep['protocol'][field]:
                raise ValueError('Main/follow-up controls differ: ' + field)
        platforms[platform] = {'main': main, 'slots': sweep}
    mac, win = platforms['Mac']['main'], platforms['Windows']['main']
    for field in ['fixed', 'workloads_sha256', 'quality_tasks_sha256', 'repeats', 'requests', 'output_tokens']:
        if mac['protocol'][field] != win['protocol'][field]:
            raise ValueError('Cross-platform controls differ: ' + field)
    for run in platforms['Windows'].values():
        if run['protocol'].get('backend') != 'Intel CPU + Vulkan' or run['protocol'].get('gpu_layers') != 14:
            raise ValueError('Expected measured Windows Intel hybrid execution')
    return platforms, audits


def phase_data(platforms):
    phases, rows = [], []
    for platform, runs in platforms.items():
        for stage in experiment(runs['main'], 'quantization')['stages']:
            if stage['stage_id'] not in ['A0_fp16', 'A2_q4']:
                continue
            values = []
            directory = stage_directory(ROOT, stage)
            for path in sorted((directory / 'results').glob('*_long_unique_c1_r*.json')):
                cell = load(path)
                if cell['concurrency'] != 1 or cell['input_tokens'] != 1024 or cell['n_predict'] != 64:
                    raise ValueError('Phase analysis needs the matched one-client long-input workload')
                for i, row in enumerate(cell['requests']):
                    t = row['final']['timings']
                    value = {'platform': platform, 'stage': stage['stage_id'],
                             'source': str(path.relative_to(ROOT)), 'request_index': i,
                             'prompt_ms': t['prompt_ms'], 'predicted_ms': t['predicted_ms']}
                    values.append(value)
                    rows.append(value)
            if len(values) != 36:
                raise ValueError('Phase means require all thirty-six requests')
            p = statistics.mean(v['prompt_ms'] for v in values) / 1000
            d = statistics.mean(v['predicted_ms'] for v in values) / 1000
            phases.append({'platform': platform, 'precision': stage['config']['precision'],
                           'prompt_s': p, 'decode_s': d, 'phase_sum_s': p + d,
                           'prefill_share': p / (p + d), 'requests': len(values)})
    return phases, rows


def matching_rows(platforms):
    rows = []
    for block, names in [('main', ['quantization', 'batching', 'cache']), ('slots', ['batching'])]:
        for name in names:
            a = experiment(platforms['Mac'][block], name)
            b = experiment(platforms['Windows'][block], name)
            if len(a['stages']) != len(b['stages']):
                raise ValueError('Unmatched stage counts')
            for mac, win in zip(a['stages'], b['stages']):
                if mac['config'] != win['config'] or mac['workloads'].keys() != win['workloads'].keys():
                    raise ValueError('Unmatched comparison configurations')
                for workload in mac['workloads']:
                    m, w = mac['workloads'][workload], win['workloads'][workload]
                    row = {'block': block, 'experiment': name, 'stage': mac['stage_id'], 'workload': workload}
                    for key in ['output_tps', 'ttft_median_ms', 'tpot_median_ms', 'latency_median_ms']:
                        row['mac_' + key], row['windows_' + key] = m[key], w[key]
                    row['mac_over_windows_throughput'] = m['output_tps'] / w['output_tps']
                    rows.append(row)
    return rows


def reference_rows(platforms):
    rows = []
    for block, names in [('main', ['quantization', 'batching', 'cache']), ('slots', ['batching'])]:
        for name in names:
            rowset = {}
            for platform, runs in platforms.items():
                exp = experiment(runs[block], name)
                for w, base in exp['stages'][0]['workloads'].items():
                    row = rowset.setdefault(w, {'block': block, 'experiment': name, 'workload': w})
                    check = exp['reference_recheck']['workloads'][w]
                    for metric in ['output_tps', 'ttft_median_ms']:
                        row[platform.lower() + '_' + metric + '_change_pct'] = analysis.change(base[metric], check[metric])
            rows.extend(rowset.values())
    return rows


def save_figure(fig, directory, name):
    for suffix in ['png', 'svg']:
        fig.savefig(directory / (name + '.' + suffix), dpi=200, bbox_inches='tight')
    analysis.plt.close(fig)


def draw_figures(platforms, phases, directory):
    plt, np = analysis.plt, analysis.np
    for block, name, filename, labels in [
            ('main', 'quantization', 'quantization', ['FP16', 'Q8_0', 'Q4_K_M']),
            ('main', 'batching', 'batching', ['1 slot', '4 slots']),
            ('main', 'cache', 'cache', ['Reuse off', 'Reuse on']),
            ('slots', 'batching', 'slots', ['1 slot', '2 slots', '4 slots'])]:
        workloads = ['long_unique', 'long_shared'] if name == 'cache' else ['short_unique', 'long_unique']
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.5))
        for ax, workload in zip(axes, workloads):
            for platform, runs in platforms.items():
                stages = experiment(runs[block], name)['stages']
                ax.errorbar(range(len(stages)), [s['workloads'][workload]['output_tps'] for s in stages],
                            yerr=[s['workloads'][workload]['output_tps_sd'] for s in stages],
                            marker='o', capsize=3, color=COLORS[platform], label=platform)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_title(NAMES[workload], fontsize=11)
            ax.set_ylim(bottom=0)
            ax.set_ylabel('Output tokens/s')
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc='upper center', ncol=2, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .85))
        save_figure(fig, directory, filename)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    p, d = [v['prompt_s'] for v in phases], [v['decode_s'] for v in phases]
    x = np.arange(4)
    ax.barh(x, p, label='Prefill', color='#247c9b')
    ax.barh(x, d, left=p, label='Decode', color='#c26230')
    ax.set_yticks(x, [v['platform'] + ' / ' + v['precision'].upper() for v in phases], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Mean engine phase time per request (s)')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.22), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    save_figure(fig, directory, 'prefill_decode')
    fig, ax = plt.subplots(figsize=(9, 2.8))
    k = np.linspace(1, 8, 150)
    for v in [p for p in phases if p['precision'] == 'fp16']:
        color = COLORS[v['platform']]
        ax.plot(k, [amdahl(v['prompt_s'], v['decode_s'], float(n)) for n in k],
                color=color, label=v['platform'])
        ceiling = v['phase_sum_s'] / v['prompt_s']
        ax.axhline(ceiling, color=color, alpha=.6, linestyle='--', label=v['platform'] + ' limit %.2fx' % ceiling)
    ax.set(xlabel='Hypothetical decode acceleration (k)', ylabel='Phase-sum speedup', xlim=(1, 8), ylim=(1, 3.6))
    ax.legend(ncol=4, frameon=False, fontsize=9, loc='lower center', bbox_to_anchor=(.5, 1.02))
    fig.tight_layout()
    save_figure(fig, directory, 'amdahl')


def report_pdf(platforms, audits, phases, paired, references, figures, destination):
    styles = getSampleStyleSheet()
    styles['Normal'].fontSize, styles['Normal'].leading, styles['Normal'].spaceAfter = 9.5, 13, 7
    styles['Heading1'].fontSize, styles['Heading1'].leading = 19, 23
    styles['Heading1'].textColor = colors.HexColor('#183747')
    styles.add(ParagraphStyle(name='Cell', fontSize=8, leading=10.5))
    styles.add(ParagraphStyle(name='Small', fontSize=8.3, leading=11, spaceAfter=6))
    story = []
    def p(text, style='Normal'):
        story.append(Paragraph(text, styles[style]))
    def page(title):
        if story:
            story.append(PageBreak())
        p(title, 'Heading1')
    def table(rows, widths, padding=6):
        cells = [[Paragraph(html.escape(str(v)), styles['Cell']) for v in row] for row in rows]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e9f0f3')),
                              ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#bccdd5')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('TOPPADDING', (0, 0), (-1, -1), padding), ('BOTTOMPADDING', (0, 0), (-1, -1), padding)]))
        story.extend([t, Spacer(1, 9)])
    def picture(name):
        img = Image(str(figures / (name + '.png')))
        ratio = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight = 510, 510 * ratio
        story.extend([img, Spacer(1, 8)])
    def exp(platform, block, name):
        return experiment(platforms[platform][block], name)
    def change(platform, name, workload, metric, block='main'):
        stages = exp(platform, block, name)['stages']
        return analysis.change(stages[0]['workloads'][workload][metric], stages[-1]['workloads'][workload][metric])
    def pairs_table(block, name):
        mac, win = exp('Mac', block, name), exp('Windows', block, name)
        rows = [['Configuration / input', 'Output tok/s', 'TTFT s', 'TPOT ms', 'Latency s']]
        for a, b in zip(mac['stages'], win['stages']):
            config = a['config']
            label = config['precision'].upper() if name == 'quantization' else ('Reuse on' if config['cache_prompt'] else 'Reuse off') if name == 'cache' else '%d slot%s' % (config['slots'], '' if config['slots'] == 1 else 's')
            for workload, av in a['workloads'].items():
                bv = b['workloads'][workload]
                rows.append([label + ' / ' + NAMES[workload].lower(),
                             '%.2f / %.2f' % (av['output_tps'], bv['output_tps']),
                             '%.2f / %.2f' % (av['ttft_median_ms'] / 1000, bv['ttft_median_ms'] / 1000),
                             '%.2f / %.2f' % (av['tpot_median_ms'], bv['tpot_median_ms']),
                             '%.2f / %.2f' % (av['latency_median_ms'] / 1000, bv['latency_median_ms'] / 1000)])
        p('Every metric pair is <b>Mac / Windows</b>. Throughput is aggregate output capacity; latency columns are means of the three run medians.', 'Small')
        table(rows, [150, 90, 90, 90, 90])
    def transition(name, block='main'):
        rows = [['Initial to final / input', 'Throughput change %', 'TTFT change %', 'TPOT change %']]
        stages = {platform: exp(platform, block, name)['stages'] for platform in platforms}
        for w in stages['Mac'][0]['workloads']:
            vals = []
            for key in ['output_tps', 'ttft_median_ms', 'tpot_median_ms']:
                changes = [analysis.change(stages[s][0]['workloads'][w][key], stages[s][-1]['workloads'][w][key]) for s in platforms]
                vals.append('%+.1f / %+.1f' % tuple(changes))
            rows.append([NAMES[w]] + vals)
        table(rows, [180, 110, 110, 110])
    total = {k: sum(v[k] for v in audits.values()) for k in ['primary_requests', 'reference_recheck_requests', 'profile_requests_excluded']}
    page('High-Performance LLM Inference and Serving')
    p('HPC Capstone Project 2 | Apple M1 and Windows Intel | Consolidated study', 'Heading2')
    p('<b>Objective:</b> deploy an open-source LLM and evaluate how quantisation, concurrent serving and prefix reuse change latency, throughput and resource behaviour under laptop memory constraints.')
    p('<b>Research question:</b> which changes improve which part of inference, and do the same tradeoffs appear on two different hardware/backend configurations?')
    table([['Recorded configuration', 'Apple M1 MacBook Air', 'Windows Intel laptop'],
           ['Host / RAM', 'Apple M1 / 8 GiB unified memory', 'Core i7-1355U / about 15.7 GiB recorded system RAM'],
           ['GPU backend / layer split', 'Metal; 29 of 29 layers offloaded', 'Intel Iris Xe, Vulkan; 14 of 29 layers offloaded; remaining layers on CPU'],
           ['Runtime and model', 'llama.cpp b12893; Qwen2.5-1.5B-Instruct', 'Same engine commit, model revision and weight-file manifest'],
           ['Diagnostics', 'Separate CPU stack samples and system VM counters', 'Separate per-thread CPU-time diagnostics and process working set']], [140, 185, 185])
    p('<b>Method:</b> baseline -> profile/diagnostic -> hypothesis -> one changed setting -> re-measure -> retain gains and degradations -> decision. Each workload boundary gets a new baseline.')
    table([['Bounded experiment', 'Configuration path', 'Fixed client load'],
           ['Weight precision', 'FP16 -> Q8_0 -> Q4_K_M; one slot, reuse off', 'One client'],
           ['Concurrent serving', 'One -> four slots; Q4_K_M, reuse off', 'Four clients'],
           ['Prefix reuse', 'Reuse off -> on; Q4_K_M, four slots', 'Four clients'],
           ['Fresh slot follow-up', 'One -> two -> four slots; Q4_K_M, reuse off', 'Four clients']], [135, 285, 90])
    p('Audited evidence: <b>%d primary requests, %d reference-recheck requests and %d separate diagnostic requests</b> across four completed runs. Cloud spending is zero.' % (total['primary_requests'], total['reference_recheck_requests'], total['profile_requests_excluded']))
    p('The cross-platform comparison describes these complete configurations. CPU, GPU, backend, layer allocation and operating system change together; it does not isolate an operating-system effect.')

    page('Controls, metrics and experiment boundaries')
    p('The model family, tokenizer inputs, weight-file manifest and engine commit are matched. Each primary stage has three warm repetitions of twelve requests per workload. Hypotheses are saved before the corresponding timed calls. Startup, warmup, priming, quality checks and separate diagnostic requests are outside primary timers.')
    table([['Control', 'Value'], ['Inputs', 'Synthetic token arrays: 128 tokens (short) or 1024 (long). Each workload has 12 prompts.'],
           ['Unrelated / shared', 'Unrelated inputs have separately generated word sequences. Long shared inputs have an identical 960-token prefix and a varying 64-token suffix.'],
           ['Outputs and sampling', 'Exactly 64 output tokens, EOS ignored, temperature 0 and seed 42 for performance. Quality tasks use natural language and natural stopping.'],
           ['Engine settings', 'Four CPU threads; total context 8192; FP16 KV; Flash Attention on; logical batch 512; microbatch 128; external RAM prompt-cache tier off.'],
           ['Client load', 'Closed-loop workers: at most one or four outstanding requests as declared. No fixed production arrival-rate claim.']], [135, 375])
    table([['Metric', 'Definition'], ['TTFT', 'Client time from immediately before HTTP send to first received token ID. Includes queueing, prompt processing and delivery.'],
           ['TPOT', '(Last-token time - first-token time) / (output tokens - 1); individual streaming pace.'],
           ['Output tokens/s', 'All successful output tokens / timed workload wall duration; aggregate serving throughput.'],
           ['Request latency', 'Client interval through the final stream event. Tables show mean run medians; figures show run-to-run sample SD.'],
           ['Engine phase intervals', 'Server final.timings.prompt_ms and predicted_ms. They are distinct from client TTFT and latency.']], [135, 375])
    p('The precision experiment uses one client. Introducing four clients for serving establishes a new baseline; that load change is not an optimisation speedup. Cache reuse introduces a shared-prefix workload with its own reuse-off reference. The fresh slot follow-up reruns both endpoints alongside two slots; its results are not pooled with the original serving experiment.')
    p('Precision and slot selection use equal-weight geometric throughput ratios across short and long workloads, subject to no loss on the fixed sanity suite. Cache selection uses shared-prefix TTFT with the same quality gate. These are declared point-estimate decisions, not universal optima or production SLOs.')

    page('Experiment A | Weight precision')
    p('<b>Baseline:</b> FP16, one client and one slot, reuse off. <b>Hypothesis:</b> reducing weight bytes may reduce memory pressure and generation time, while different quantised kernels can change prompt processing. <b>One change:</b> FP16 -> Q8_0, then Q8_0 -> Q4_K_M.')
    picture('quantization')
    pairs_table('main', 'quantization')
    transition('quantization')
    chosen = [exp(s, 'main', 'quantization')['decision']['selected_config']['precision'].upper() for s in platforms]
    p('The throughput selections are Mac %s and Windows %s, subject to the sanity-suite gate. Weight files decrease from 3.316 GiB (FP16) to 1.764 GiB (Q8) and 1.041 GiB (Q4). File size is an exact dependency property, not total process/GPU memory.' % tuple(chosen))
    p('FP16 -> Q4 long-input TTFT changes are Mac %+.1f%% and Windows %+.1f%%. The opposite directions in these runs show that reduced weight storage does not predict every phase. Page 7 examines the server intervals behind the end-to-end results.' %
      tuple(change(s, 'quantization', 'long_unique', 'ttft_median_ms') for s in platforms))

    page('Experiment B | Concurrent serving')
    p('<b>New baseline:</b> four clients send Q4_K_M requests to one active slot, reuse off. <b>Observation:</b> the sampled deferred queue reaches three. <b>Hypothesis:</b> admitting four active sequences may reduce waiting and improve aggregate throughput, while each stream may slow. <b>One change:</b> one -> four slots.')
    picture('batching')
    pairs_table('main', 'batching')
    transition('batching')
    p('Both systems reduced the sampled maximum deferred queue from three to zero and cut TTFT substantially. Throughput improved, but TPOT worsened: the same hardware now serves multiple active sequences. Four slots were retained for aggregate throughput; one slot still streamed its active request faster.')
    p('On long inputs, Windows TTFT changed by %+.1f%%, while total request latency changed by %+.1f%%. The answer starts earlier without finishing proportionally earlier. Concurrent prompt/generation intervals overlap, so they must not be summed as device busy time.' %
      (change('Windows', 'batching', 'long_unique', 'ttft_median_ms'), change('Windows', 'batching', 'long_unique', 'latency_median_ms')))

    page('Experiment C | Prefix reuse')
    p('<b>New baseline:</b> four clients, four slots and Q4_K_M with reuse off. Both settings prime the identical 960-token prefix into every slot outside timing. <b>Hypothesis:</b> saved prompt computation helps repeated-prefix traffic; unrelated inputs offer little reusable work. <b>One change:</b> cache_prompt off -> on.')
    picture('cache')
    pairs_table('main', 'cache')
    transition('cache')
    hits = []
    intervals = []
    for system in platforms:
        off, on = exp(system, 'main', 'cache')['stages']
        hits.append('%s %.1f shared / %.1f unrelated' % (system, on['workloads']['long_shared']['mean_reused_prompt_tokens'], on['workloads']['long_unique']['mean_reused_prompt_tokens']))
        intervals.append('%s %.3f -> %.3f s' % (system, off['workloads']['long_shared']['engine_prompt_mean_ms'] / 1000, on['workloads']['long_shared']['engine_prompt_mean_ms'] / 1000))
    p('Mean reused tokens per request with reuse on: %s. Reuse-off requests report zero. This verifies in-slot prefix reuse; it is not an answer cache or an external KV offload experiment.' % '; '.join(hits))
    p('Shared-prefix mean prompt intervals: %s. All 64 output tokens remained. TPOT also fell under concurrency, consistent with less prefill interference; this is not proof of a faster decode kernel.' % '; '.join(intervals))
    p('Unrelated-input throughput changed by Mac %+.1f%% and Windows %+.1f%%. Windows unrelated-input TTFT fell despite negligible reuse, while its later reference also drifted. That control is retained and is not strong evidence of a caching benefit.' %
      tuple(change(s, 'cache', 'long_unique', 'output_tps') for s in platforms))

    page('Follow-up | One, two and four slots')
    p('<b>Question:</b> does two-slot serving offer an intermediate tradeoff? Both platforms rerun one and four slots together with two. Four clients, Q4_K_M, reuse off, input/output lengths and all other declared settings remain fixed. Total context remains 8192, partitioned into 8192/4096/2048 positions per slot; all prompts fit.')
    picture('slots')
    pairs_table('slots', 'batching')
    p('Sampled maximum deferred queues are 3, 2 and 0 as active slots increase. Four slots provide the lowest TTFT on both setups and the highest short-input throughput. Four slots have the highest equal-weight throughput selection score on each platform, without a sanity-suite regression.')
    best = {s: max(exp(s, 'slots', 'batching')['stages'], key=lambda stage: stage['workloads']['long_unique']['output_tps']) for s in platforms}
    win_slots = exp('Windows', 'slots', 'batching')
    win_two, win_four = [s['workloads']['long_unique']['output_tps'] for s in win_slots['stages'][1:]]
    win_drift = analysis.change(win_slots['stages'][0]['workloads']['long_unique']['output_tps'], win_slots['reference_recheck']['workloads']['long_unique']['output_tps'])
    p('Long-input throughput peaks at %d slots on Mac (%.2f tokens/s) and %d slots on Windows (%.2f tokens/s). Windows two versus four slots differs by %+.1f%%; its separate one-slot reference drift is %+.1f%%. The small edge relative to drift is not a statistically established optimum.' %
      (best['Mac']['config']['slots'], best['Mac']['workloads']['long_unique']['output_tps'], best['Windows']['config']['slots'], best['Windows']['workloads']['long_unique']['output_tps'], analysis.change(win_four, win_two), win_drift))
    mac_slots = exp('Mac', 'slots', 'batching')
    mac_one, mac_two = [s['workloads']['long_unique']['output_tps'] for s in mac_slots['stages'][:2]]
    mac_drift = analysis.change(mac_one, mac_slots['reference_recheck']['workloads']['long_unique']['output_tps'])
    p('Mac long-input throughput changes from %.2f at one slot to %.2f at two; its later one-slot reference changes by %+.1f%%. Ordered measurements cannot confidently assign the small difference to slots alone. All positive and negative results remain in the journals.' % (mac_one, mac_two, mac_drift))

    page('Prefill and decode | A shifting dominant phase')
    p('<b>An optimisation can shift the bottleneck rather than improve every part of inference.</b> These bars use one-client, one-slot requests with 1024 input tokens, 64 output tokens and reuse off. They sum server phase intervals, not client request latency or GPU utilisation.')
    picture('prefill_decode')
    table([['Platform / precision', 'Prefill s', 'Decode s', 'Phase sum s', 'Prefill share']] +
          [[v['platform'] + ' / ' + v['precision'].upper(), '%.3f' % v['prompt_s'], '%.3f' % v['decode_s'],
            '%.3f' % v['phase_sum_s'], '%.1f%%' % (100 * v['prefill_share'])] for v in phases], [190, 80, 80, 80, 80])
    p('<b>Where the numbers come from:</b> for each platform/precision, the builder reads all 36 long-input requests (12 x 3), averages final.timings.prompt_ms and predicted_ms, and divides by 1000. The 144 individual rows and exact source files are exported to output/analysis/phase_requests.csv.')
    grouped = {s: [v for v in phases if v['platform'] == s] for s in platforms}
    a, b = grouped['Mac']
    p('For FP16 on Mac, %.2f ms becomes %.2f s of prompt processing and %.2f ms becomes %.2f s of generation. Q4 changes these to %.2f s and %.2f s. Decode changes by %+.1f%%; prompt processing changes by %+.1f%%. The larger phase shifts from decode to prefill in these measurements.' %
      (a['prompt_s'] * 1000, a['prompt_s'], a['decode_s'] * 1000, a['decode_s'], b['prompt_s'], b['decode_s'], analysis.change(a['decode_s'], b['decode_s']), analysis.change(a['prompt_s'], b['prompt_s'])))
    a, b = grouped['Windows']
    p('Windows reaches the same dominant-phase shift through a different trajectory: prefill/decode change from %.2f/%.2f s to %.2f/%.2f s. Different backend kernels and hybrid execution are plausible contributors, but timing data cannot separate their individual effects.' % (a['prompt_s'], a['decode_s'], b['prompt_s'], b['decode_s']))
    p('This is a workload-specific phase analysis. Longer outputs, shorter inputs or a different model may change the balance. No measured compute-bound or bandwidth-bound GPU classification is claimed.')

    page('Amdahl | The unchanged phase limits speedup')
    p('<b>Hypothetical illustration, not another measured result.</b> Let P be the FP16 mean prompt interval and D its mean generation interval. If generation alone accelerates by k and prompt time stays fixed:')
    p('<b>Phase-sum speedup = (P + D) / (P + D/k)</b><br/>Equivalently, 1 / ((1 - f) + f/k), where f = D/(P + D).')
    picture('amdahl')
    table([['FP16 baseline', 'Prefill s', 'Decode s', '2x faster decode', 'Infinite-decode ceiling']] +
          [[v['platform'], '%.3f' % v['prompt_s'], '%.3f' % v['decode_s'], '%.2fx' % amdahl(v['prompt_s'], v['decode_s'], 2),
            '%.2fx' % (v['phase_sum_s'] / v['prompt_s'])] for v in phases if v['precision'] == 'fp16'], [130, 80, 80, 110, 110])
    p('The table shows why doubling one phase does not double the phase sum. Windows has a lower decode-only ceiling because prompt processing occupies a larger fraction of its FP16 baseline. Unmodelled request overhead can further constrain end-to-end gains.')
    p('Actual quantisation changed both measured phases on each platform. It violates the unchanged-P assumption, so the curves must not be presented as predictions of Q4 speedup. They explain why speeding up one part does not multiply whole-request performance by the same factor.')
    p('One, two and four serving slots share the same physical hardware. They are not one, two and four processors. The slot results are not a processor-scaling fit to Amdahl or Gustafson laws.')
    p('Reference: <link href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#scaling-of-workloads">NVIDIA CUDA C++ Best Practices Guide: Scaling of Workloads</link>. The formula is used as a partial-program acceleration illustration.', 'Small')

    page('Profiling and resource evidence')
    p('Values below use the long unrelated workload, except cache stages, which use long shared inputs. Prompt and decode intervals are mean per-request elapsed time and can overlap under concurrency. Queue peaks come from periodic samples.')
    for platform in platforms:
        p(platform + ' diagnostics', 'Heading2')
        headings = ['Stage', 'Prompt ms', 'Decode ms', 'Queue max'] + (['Swap-in MiB/run', 'Metal wait / main samples'] if platform == 'Mac' else ['Working set MiB', 'Thread CPU ms'])
        rows = [headings]
        for name in ['quantization', 'batching', 'cache']:
            for stage in exp(platform, 'main', name)['stages']:
                v = stage['workloads']['long_shared' if name == 'cache' else 'long_unique']
                prof = stage['profile']
                extra = ['%.1f' % v['swapins_mib'], '%s / %s' % (prof['metal_wait_samples'], prof['main_thread_samples'])] if platform == 'Mac' else ['%.1f' % v['peak_rss_mib'], '%.0f' % prof['cpu_ms']]
                rows.append([stage['stage_id'], '%.1f' % v['engine_prompt_mean_ms'], '%.1f' % v['engine_decode_mean_ms'], v['requests_deferred_max']] + extra)
        table(rows, [95, 70, 75, 65, 95, 110], padding=4.5)
    p('Mac stack samples locate host waits on Metal command completion; they do not measure GPU occupancy or bandwidth. Swap-in is a system-wide logical page-count delta, not process-specific disk traffic. The FP16 paging observations motivate a memory-pressure hypothesis but cannot isolate its causal effect.')
    p('Windows per-thread user/kernel CPU-time deltas cover a separate approximately five-second window. They show host CPU activity, not stack frames, GPU bottlenecks or paging. Working set is the mean of per-repeat peak process RSS. The two platforms\' diagnostic columns measure different quantities and must not be compared numerically.')

    page('Reference rechecks, quality and uncertainty')
    p('Each experiment repeats its original reference once after the candidate stages. Rechecks remain separate from the three-repetition initial baseline. The table shows the later reference\'s percentage change; metric pairs are Mac / Windows.')
    table([['Reference / input', 'Throughput change %', 'TTFT change %']] +
          [[('Slot follow-up' if r['block'] == 'slots' else r['experiment']) + ' / ' + NAMES[r['workload']].lower(),
            '%+.1f / %+.1f' % (r['mac_output_tps_change_pct'], r['windows_output_tps_change_pct']),
            '%+.1f / %+.1f' % (r['mac_ttft_median_ms_change_pct'], r['windows_ttft_median_ms_change_pct'])] for r in references], [250, 130, 130])
    p('Error bars show sample SD across three within-stage repetitions, not confidence intervals. They do not capture all between-stage drift. The rechecks expose some drift but do not remove stage-order, temperature, background-load or clock-frequency confounding.')
    scores = [s['quality_correct'] for runs in platforms.values() for run in runs.values() for e in run['experiments'] for s in e['stages']]
    score_text = ('All %d primary configurations scored %d/40' % (len(scores), min(scores)) if min(scores) == max(scores)
                  else 'The %d primary configurations scored between %d/40 and %d/40' % (len(scores), min(scores), max(scores)))
    p(score_text + ' on the same easy arithmetic, factual and extraction sanity suite. Answers are stored separately from timed synthetic workloads and exact-match scores are recomputed during audit. Equal scores do not establish broad answer-quality equivalence.')
    p('Synthetic prompts control input length and reuse opportunities; they are not representative conversations or documents. All timed outputs are forced to 64 tokens. Tail statistics from this small workload are descriptive, not a production p95/SLO or failure-capacity guarantee.')
    p('Power, clocks, GPU bandwidth, occupancy, temperature and background activity were not collected comparably on both setups. Windows Vulkan driver and original psutil versions were not recorded. The setup now pins dependencies for future runs; it does not retroactively fill those gaps.')

    page('Conclusions and reproducibility')
    ratios = [r['mac_over_windows_throughput'] for r in paired]
    p('<b>Quantisation:</b> both systems improved throughput and generation pace with Q4, but first-token latency moved in opposite directions. Saved weight bytes alone do not predict every phase.')
    p('<b>Concurrent serving:</b> more active slots relieve queueing and can raise total throughput while increasing time between tokens for each user. Four slots were selected by the declared cross-workload throughput score, not as a universal interactive optimum.')
    p('<b>Prefix reuse:</b> long shared inputs benefit substantially on both systems. The unrelated control does not support a general benefit. Reused-token counts and matched priming tie the result to saved prompt computation.')
    p('<b>Hardware comparison:</b> the Mac had higher mean output throughput in all %d matched primary configuration/workload rows, by %.2fx to %.2fx. These observations compare the recorded 29/29 Metal and 14/29 Vulkan-plus-CPU setups; they do not prove a general Mac-versus-Windows, GPU or operating-system speedup.' % (len(paired), min(ratios), max(ratios)))
    table([['Study', 'Mac run', 'Windows run']] +
          [[label, platforms['Mac'][key]['run_id'], platforms['Windows'][key]['run_id']] for key, label in [('main', 'Main study'), ('slots', 'Slot follow-up')]], [100, 205, 205])
    p('<b>Regenerate without inference:</b> install the analysis dependencies, then run .venv/bin/python scripts/build_report.py (or .venv\\Scripts\\python.exe on Windows). The builder audits all four raw runs, recomputes metric summaries, generates CSVs and PNG/SVG figures, and writes this single report. It does not start a model server.')
    p('experiments/submission.json indexes the four runs, audit, derived evidence and report. Raw declarations, requests, quality answers, logs and the code snapshots actually used are retained under experiments/runs/. Future Windows and Mac benchmark runs use the supported scripts/stepwise.py entry point with platform-specific pointers. Download the repository ZIP from GitHub main for code submission; weights and engine binaries are installed separately.')
    p('Upstream components: <link href="https://github.com/ggml-org/llama.cpp/blob/103b19e9ffff215509c9066a128dfea86cf68069/tools/server/README.md">llama.cpp server at commit 103b19e9f</link>; <link href="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9">Qwen2.5-1.5B-Instruct-GGUF pinned revision</link>. Weight hashes and official runtime release digests are included in data/. Quantisation, kernels, batching and prefix reuse are upstream implementations; the project implements the controlled evaluation and analysis.', 'Small')
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#647780'))
        canvas.drawString(42, 24, 'HPC Capstone | Consolidated Apple M1 and Windows Intel study')
        canvas.drawRightString(568, 24, str(doc.page))
    SimpleDocTemplate(str(destination), pagesize=(612, 792), leftMargin=42, rightMargin=42,
                      topMargin=38, bottomMargin=42, title='High-Performance LLM Inference and Serving').build(
                          story, onFirstPage=footer, onLaterPages=footer)


def main():
    platforms, audits = read_runs()
    phases, requests = phase_data(platforms)
    pairs, references = matching_rows(platforms), reference_rows(platforms)
    figures = ROOT / 'output/figures'
    output = ROOT / 'output/analysis'
    figures.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    draw_figures(platforms, phases, figures)
    csv_file(output / 'cross_platform.csv', pairs)
    csv_file(output / 'reference_checks.csv', references)
    csv_file(output / 'phases.csv', phases)
    csv_file(output / 'phase_requests.csv', requests)
    totals = {k: sum(a[k] for a in audits.values()) for k in ['primary_requests', 'reference_recheck_requests', 'profile_requests_excluded']}
    checked = {'runs': audits, 'totals': totals, 'matched_primary_rows': len(pairs), 'errors': []}
    (output / 'audit.json').write_text(json.dumps(checked, indent=2) + '\n')
    report = ROOT / 'output/pdf/HPC_LLM_Inference_Report.pdf'
    report.parent.mkdir(parents=True, exist_ok=True)
    report_pdf(platforms, audits, phases, pairs, references, figures, report)
    if len(PdfReader(report).pages) != 11:
        raise ValueError('Expected eleven report pages; inspect pagination before delivery')
    sources = []
    for platform, runs in platforms.items():
        for block, run in runs.items():
            p = run['_directory'] / 'run.json'
            sources.append({'platform': platform, 'study': block, 'directory': str(run['_directory'].relative_to(ROOT)),
                            'run_manifest_sha256': text_sha256(p)})
    manifest = {'report': str(report.relative_to(ROOT)), 'report_sha256': sha256(report),
                'audit': 'output/analysis/audit.json', 'cross_platform': 'output/analysis/cross_platform.csv',
                'phase_requests': 'output/analysis/phase_requests.csv', 'runs': sources,
                'builder_sha256': text_sha256(Path(__file__)),
                'text_hash_normalization': 'CRLF converted to LF; report SHA-256 uses the original PDF bytes'}
    (ROOT / 'experiments/submission.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Consolidated report:', report)
    print('Audit totals:', totals)
    print('Matched rows:', len(pairs), '| phase-source requests:', len(requests))


if __name__ == '__main__':
    main()
