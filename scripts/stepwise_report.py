#!/usr/bin/env python3
"""Read one completed stepwise run and explain each configuration transition."""
import argparse
import csv
import datetime
import html
import json
import os
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak

from stepwise import audit_cell, require_one_change, EXPERIMENTS

METRICS = ['output_tps', 'ttft_median_ms', 'tpot_median_ms', 'latency_median_ms']
NAMES = {'short_unique': 'Short unrelated', 'long_unique': 'Long unrelated', 'long_shared': 'Long shared'}
PALETTE = ['#657a8a', '#257c9c', '#c36632']
plt.rcParams.update({'font.size': 12, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.axisbelow': True, 'axes.grid': True, 'grid.alpha': .16})


def change(before, after):
    return 100 * (after / before - 1) if before else None


def transitions(experiment):
    rows = []
    stages = experiment['stages']
    for i, stage in enumerate(stages[1:], 1):
        previous = stages[i - 1]
        require_one_change(previous['config'], stage['config'], EXPERIMENTS[experiment['name']]['change'])
        for workload, after in stage['workloads'].items():
            before = previous['workloads'][workload]
            baseline = stages[0]['workloads'][workload]
            row = {'experiment': experiment['name'], 'from_stage': previous['stage_id'],
                   'to_stage': stage['stage_id'], 'workload': workload}
            for metric in METRICS:
                row[metric + '_before'] = before[metric]
                row[metric + '_after'] = after[metric]
                row[metric + '_change_pct'] = change(before[metric], after[metric])
                row[metric + '_vs_initial_pct'] = change(baseline[metric], after[metric])
            rows.append(row)
    return rows


def audit(run_dir, run):
    main_requests = recheck_requests = profile_requests = 0
    sources = []
    windows_vulkan = run['protocol'].get('backend') == 'Intel CPU + Vulkan'
    for exp in run['experiments']:
        for stage in exp['stages'] + [exp['reference_recheck']]:
            directory = ROOT.joinpath(*PureWindowsPath(stage['directory']).parts)
            declaration = stage['hypothesis']
            if stage in exp['stages'] and not stage['profile']:
                raise ValueError('Stage lacks profiling evidence: ' + stage['stage_id'])
            files = sorted((directory / 'results').glob('*.json'))
            expected = len(EXPERIMENTS[exp['name']]['workloads']) * declaration['repeats']
            if len(files) != expected:
                raise ValueError('Missing result cells: ' + str(directory))
            for path in files:
                cell = json.loads(path.read_text())
                audit_cell(cell)
                if cell['cache_prompt'] != stage['config']['cache_prompt']:
                    raise ValueError('Cache setting changed within stage')
                if cell['concurrency'] != EXPERIMENTS[exp['name']]['clients']:
                    raise ValueError('Client load changed within experiment')
                slots = cell['slots_before']
                if len(slots) != stage['config']['slots'] or any(
                        s['n_ctx'] != run['protocol']['fixed']['context_tokens'] // len(slots)
                        for s in slots):
                    raise ValueError('Effective slot/context configuration differs from declaration')
                if cell['n_requests'] != run['protocol']['requests'] or cell['n_predict'] != run['protocol']['output_tokens']:
                    raise ValueError('Request/output controls changed')
                if datetime.datetime.fromisoformat(declaration['written_at']) > datetime.datetime.fromisoformat(cell['measurement_call_started_at']):
                    raise ValueError('Hypothesis was written after measurement began')
                if declaration['kind'] == 'baseline_recheck':
                    recheck_requests += len(cell['requests'])
                else:
                    main_requests += len(cell['requests'])
                sources.append(str(path.relative_to(ROOT)))
            if windows_vulkan or stage in exp['stages']:
                log = (directory / 'logs/server.log').read_text(encoding='utf-8')
                layers = run['protocol']['gpu_layers'] if windows_vulkan else 29
                if f'offloaded {layers}/29 layers to GPU' not in log:
                    raise ValueError(f'{layers}-layer GPU offload was not confirmed in {directory}')
                if windows_vulkan and ('using device Vulkan0 (Intel(R) Iris(R) Xe Graphics)' not in log
                                       or 'flash_attn            = enabled' not in log):
                    raise ValueError(f'Intel Vulkan device or Flash Attention was not confirmed in {directory}')
            if stage in exp['stages']:
                profile_path = directory.joinpath(*PureWindowsPath(stage['profile']['performance_source']).parts)
                profile_cell = json.loads(profile_path.read_text())
                audit_cell(profile_cell)
                profile_requests += len(profile_cell['requests'])
    return {'primary_requests': main_requests, 'reference_recheck_requests': recheck_requests,
            'profile_requests_excluded': profile_requests,
            'primary_and_recheck_output_tokens': (main_requests + recheck_requests) * run['protocol']['output_tokens'],
            'effective_slot_context_checked': True, 'gpu_offload_confirmed': True,
            'hypothesis_timestamps_checked': True, 'errors': [], 'performance_sources': sources}


def figures(experiment, directory):
    stages = experiment['stages']
    workloads = EXPERIMENTS[experiment['name']]['workloads']
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, metric, label in zip(axes, METRICS[:3], ['Output tokens / second', 'Median TTFT (ms)', 'Median TPOT (ms)']):
        x = np.arange(len(workloads))
        width = .8 / len(stages)
        for i, stage in enumerate(stages):
            vals = [stage['workloads'][w][metric] for w in workloads]
            err = [stage['workloads'][w][metric + '_sd'] for w in workloads]
            ax.bar(x - .4 + width / 2 + i * width, vals, width=width, yerr=err,
                   capsize=3, color=PALETTE[i], label=stage['stage_id'])
        ax.set_xticks(x, [NAMES[w].replace(' ', '\n', 1) for w in workloads])
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(stages), fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    for suffix in ['png', 'svg']:
        fig.savefig(directory / (experiment['name'] + '.' + suffix), dpi=200)
    plt.close(fig)


def csv_output(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def journal(experiments, destination, run):
    lines = ['# Stepwise experiment journal', '', 'Run: `' + run['run_id'] + '`', '',
             'All signed percentages are AFTER / BEFORE - 1. Throughput increases are favourable; latency increases are degradations. Small changes may reflect run variation.', '']
    for exp in experiments:
        name = exp['name']
        lines += ['## ' + EXPERIMENTS[name]['title'], '', EXPERIMENTS[name]['boundary'], '']
        for stage in exp['stages']:
            declaration = stage['hypothesis']
            lines += ['### ' + stage['stage_id'], '', '**Configuration:** `' + json.dumps(stage['config'], sort_keys=True) + '`', '',
                      '**Observation:** ' + declaration['observation'], '',
                      '**Hypothesis:** ' + declaration['hypothesis'], '',
                      '**One change:** `' + json.dumps(declaration['changed_fields']) + '`', '',
                      '**Profile and raw data:** `' + stage['directory'] + '`', '',
                      '| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |',
                      '| --- | ---: | ---: | ---: | ---: |']
            for w, s in stage['workloads'].items():
                lines.append('| %s | %.2f +/- %.2f | %.1f | %.1f | %s |' %
                             (NAMES[w], s['output_tps'], s['output_tps_sd'], s['ttft_median_ms'],
                              s['tpot_median_ms'], s['requests_deferred_max']))
            lines += ['', 'Quality sanity check: %d/%d.' % (stage['quality_correct'], stage['quality_total']), '']
        lines += ['### Stage-to-stage changes', '',
                  '| Transition | Workload | Throughput change | TTFT change | TPOT change |',
                  '| --- | --- | ---: | ---: | ---: |']
        for r in transitions(exp):
            lines.append('| %s -> %s | %s | %+.1f%% | %+.1f%% | %+.1f%% |' %
                         (r['from_stage'], r['to_stage'], NAMES[r['workload']],
                          r['output_tps_change_pct'], r['ttft_median_ms_change_pct'], r['tpot_median_ms_change_pct']))
        lines += ['', '**Decision:** carry forward `' + exp['decision']['selected_stage'] + '`.', '',
                  exp['decision']['reason'], '', '**Next:** ' + exp['decision']['next_step'], '']
    lines += ['## Interpretation limits', '',
              'Profiles are separate CPU stack samples and do not measure GPU bandwidth. Queue gauges are sampled and can miss brief peaks. RSS is not unique physical GPU memory. Paging counters are system-wide logical page counts. Stages are ordered; baseline rechecks expose some drift but do not eliminate ordering or background-load confounding. Three repetitions and the small quality suite do not establish production SLOs or broad quality equivalence.', '']
    destination.write_text('\n'.join(lines))


def pdf(experiments, directory, run, checked, destination):
    hardware = run.get('windows_hardware')
    styles = getSampleStyleSheet()
    styles['Normal'].fontSize = 9.5
    styles['Normal'].leading = 13
    styles['Normal'].spaceAfter = 7
    styles['Heading1'].fontSize = 18
    styles['Heading1'].leading = 22
    styles['Heading1'].textColor = colors.HexColor('#183747')
    styles.add(ParagraphStyle(name='SmallCell', fontSize=8, leading=10.5))
    story = []
    def p(text, style='Normal'):
        story.append(Paragraph(text, styles[style]))
    def title(text):
        p(text, 'Heading1')
    def table(rows, widths):
        cells = [[Paragraph(html.escape(str(v)), styles['SmallCell']) for v in row] for row in rows]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#edf2f5')),
                              ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#c7d1d8')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('TOPPADDING', (0, 0), (-1, -1), 6),
                              ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
        story.extend([t, Spacer(1, 10)])
    def image(path):
        img = Image(str(path))
        aspect = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight, img.hAlign = 510, 510 * aspect, 'LEFT'
        story.extend([img, Spacer(1, 10)])
    def signed(value):
        return '%+.1f%%' % value
    title('LLM Serving Through Measured Changes')
    if hardware:
        p('HPC Capstone Project 2 | Windows 11 | Intel CPU and integrated GPU', 'Heading2')
        p('Intel Core i7-1355U | Intel Iris Xe Graphics | %.1f GiB system RAM' % (hardware['ram_bytes'] / 2**30))
    else:
        p('HPC Capstone Project 2 | Apple M1 MacBook Air | 8 GB unified memory', 'Heading2')
    p('Run: ' + run['run_id'] + '<br/>Scope: ' + run['requested_experiments'] + '<br/>Started: ' + run['started_at'] + '<br/>Completed: ' + run['completed_at'])
    if run.get('followup_run_id'):
        p('Pages 7-9 cover phase timing, an Amdahl illustration and the one-, two- and four-slot follow-up. '
          'Follow-up run: ' + run['followup_run_id'] + '.')
    p('<b>Method:</b> establish a baseline, inspect a profile, state a hypothesis, change one setting, re-measure, record gains and degradations, then decide what to retain.')
    table([['Experiment', 'Fixed workload boundary', 'Only changed factor']] +
          [[EXPERIMENTS[e['name']]['title'], '%d clients; %s' % (EXPERIMENTS[e['name']]['clients'], ', '.join(NAMES[w] for w in EXPERIMENTS[e['name']]['workloads'])), EXPERIMENTS[e['name']]['change']]
           for e in experiments], [100, 300, 110])
    p('A workload change establishes a new baseline. No speedup is calculated across experiment boundaries. Candidates are declared in advance; regressions remain in the record. The requested sequence stops after its declared questions, rather than adding techniques until a favourable result appears.')
    title('Measurement controls')
    p('The same Qwen2.5-1.5B-Instruct model family, tokenizer and pinned llama.cpp b12893 engine are used. All timed performance requests generate exactly 64 tokens; input lengths are 128 or 1024 tokens. Each stage has three warm repetitions of 12 requests per workload. Error bars show sample SD across repetitions, not confidence intervals.')
    slot_path = 'one, two and four' if run['protocol'].get('slot_sweep') else 'one versus four'
    p('All stages use four CPU threads, an 8192-position total context budget, FP16 KV, Flash Attention on, 512 logical batch tokens and 128 microbatch tokens. Concurrent-serving tests compare ' + slot_path + ' slots under the same four-client load. Prefix tests prime the same 960-token prefix into every slot for both configurations and exclude priming from timing.')
    if hardware:
        p('llama.cpp offloaded 14 of 29 layers to the Intel Iris Xe integrated GPU through Vulkan. The Intel CPU handled the remaining layers. This split was fixed throughout the Windows study.')
        p('Each stage has a separate Windows thread CPU-time diagnostic of about five seconds and a 40-task exact-match sanity check. Timed runs sample queue gauges and process working set.')
    else:
        p('Every main stage has a separate 5-second CPU stack profile and a 40-task natural-language quality sanity check. The benchmark samples server queue gauges and OS memory counters once per polling cycle. Heavy stack sampling and quality requests are outside timed benchmark summaries.')
    p('<b>Audit:</b> %d primary requests and %d reference-recheck requests passed token and cache-control checks. %d profiling requests are excluded from headline results. Cloud spending is zero.' %
      (checked['primary_requests'], checked['reference_recheck_requests'], checked['profile_requests_excluded']))
    if not hardware:
        p('Complete hypotheses, raw request streams, profiles and signed metric changes are linked by stage in the experiment journals. The main study and serving-slot follow-up retain separate baselines; measurements are not pooled across runs.')

    for exp in experiments:
        story.append(PageBreak())
        name = exp['name']
        title(EXPERIMENTS[name]['title'])
        p(EXPERIMENTS[name]['boundary'])
        if hardware and name == 'batching' and run.get('followup_run_id'):
            p('This page shows the original Windows slot experiment. Page 9 reports the fresh one-, two- and four-slot run.')
        configuration_labels = []
        for stage in exp['stages']:
            c = stage['config']
            configuration_labels.append('%s [%s / %d slots / reuse %s / quality %d/40]' %
              (stage['stage_id'], c['precision'], c['slots'], 'on' if c['cache_prompt'] else 'off', stage['quality_correct']))
        p('Configuration path: ' + ' to '.join(configuration_labels))
        for stage in exp['stages'][1:]:
            brief = stage['hypothesis']['hypothesis'].split('. ', 1)[0]
            p('<b>%s hypothesis:</b> %s. Full observations and hypotheses are in the journal.' % (stage['stage_id'], html.escape(brief.rstrip('.'))))
        image(directory / 'figures' / (name + '.png'))
        rows = [['Adjacent transition / workload', 'Output tok/s before to after', 'TTFT ms before to after', 'TPOT ms before to after']]
        for r in transitions(exp):
            values = []
            for metric in METRICS[:3]:
                values.append('%.2f to %.2f (%s)' % (r[metric + '_before'], r[metric + '_after'], signed(r[metric + '_change_pct'])))
            rows.append([r['from_stage'] + ' to ' + r['to_stage'] + ' / ' + NAMES[r['workload']]] + values)
        table(rows, [180, 110, 110, 110])
        p('Percentages are AFTER / BEFORE - 1: throughput increases are favourable; latency increases are degradations. Small changes can reflect run variation.', 'SmallCell')
        p('<b>Decision:</b> retain ' + exp['decision']['selected_stage'] + '. The declared selection policy and all candidate results remain in the journal.')
        if name == 'cache':
            hit = exp['stages'][-1]['workloads']
            p('With reuse enabled, the engine reused a mean of %.1f prompt tokens per unrelated request and %.1f per shared-prefix request. The benchmark averaged each final response\'s timings.cache_n across 12 requests per repeat and then across three repeats. Both configurations began with warm slot priming.' %
              (hit['long_unique']['mean_reused_prompt_tokens'], hit['long_shared']['mean_reused_prompt_tokens']))
        p('<b>Next boundary:</b> ' + exp['decision']['next_step'])

    story.append(PageBreak())
    title('Profiling evidence behind the hypotheses')
    p('The table uses the representative long-input workload. Engine prompt and generation intervals can overlap across concurrent requests. Queue maxima come from periodic samples.')
    profile_columns = ['Working set MiB', 'CPU time ms'] if hardware else ['Swap-in MiB/run', 'Metal wait / main samples']
    rows = [['Stage', 'Prompt ms', 'Generation ms', 'Sampled queue max'] + profile_columns]
    for exp in experiments:
        for stage in exp['stages']:
            w = 'long_shared' if exp['name'] == 'cache' else 'long_unique'
            s, prof = stage['workloads'][w], stage['profile']
            if hardware:
                profile_values = ['%.1f' % s['peak_rss_mib'], '%.0f' % prof['cpu_ms']]
            else:
                profile_values = ['%.1f' % s['swapins_mib'] if s['swapins_mib'] is not None else 'unavailable',
                                  '%s / %s' % (prof['metal_wait_samples'], prof['main_thread_samples'])]
            rows.append([stage['stage_id'], '%.1f' % s['engine_prompt_mean_ms'], '%.1f' % s['engine_decode_mean_ms'],
                         s['requests_deferred_max']] + profile_values)
    table(rows, [95, 70, 85, 80, 80, 100])
    if hardware:
        p('The Windows diagnostic sums per-thread user and kernel CPU time. Working set is the mean of each repeat\'s peak process resident memory. These measurements describe host activity and memory. GPU occupancy, bandwidth and thermal behaviour remain unmeasured.')
    else:
        p('CPU waits on Metal command completion locate time waiting for backend work. They do not prove whether the GPU is limited by bandwidth or arithmetic. No GPU hardware-counter or roofline measurement is claimed. Memory pressure and weight footprint motivate quantisation as a hypothesis; the matched re-measurement tests its end-to-end effect.')
    p('TTFT includes queueing and prompt processing; TPOT describes streaming pace. In the shared-prefix test TPOT also fell, while all 64 generation steps remained. Reduced prefill interference under four-client load is a plausible explanation, not proof of a faster decode kernel.')
    p('Weight-file sizes are exact dependency properties: FP16 %.3f GiB, Q8 %.3f GiB and Q4 %.3f GiB. Sampled process RSS is recorded separately and must not be interpreted as total physical GPU memory.' %
      tuple(run['model_manifest']['qwen2.5-1.5b-instruct-' + q + '.gguf']['size'] / 2**30 for q in ['fp16', 'q8_0', 'q4_k_m']))
    p('The journal links each hypothesis to the previous numerical observations and profile. The audit checks that the hypothesis precedes the next measurement, and verifies effective slot capacity and GPU offload. Error bars describe within-stage variation; they do not capture all between-stage drift.')
    title('Decision policy')
    p('Precision and slot selection use the equal-weight geometric mean of throughput ratios across the two workloads, subject to no loss on the small quality suite. This objective is recorded before measurement. It selects a working configuration by point estimates; it does not imply statistical significance, an SLO, or broad answer-quality equivalence.')
    p('Prefix reuse is retained for shared-prefix traffic if its mean median TTFT improves without a sanity-suite regression. Unrelated-input results are a control and are not hidden if they show no benefit or a slowdown. No additional techniques are required to make the project look successful.')

    story.append(PageBreak())
    title('Reference rechecks and interpretation')
    p('Each original reference is measured once again after that experiment. These checks are kept separate from the original three-repetition baseline. They reveal some time-dependent drift; they do not eliminate ordering, background-load or thermal confounding.')
    rows = [['Reference / workload', 'Initial tok/s', 'Recheck tok/s', 'Change', 'Initial TTFT ms', 'Recheck TTFT ms']]
    for exp in experiments:
        base, check = exp['stages'][0], exp['reference_recheck']
        for w, before in base['workloads'].items():
            after = check['workloads'][w]
            rows.append([EXPERIMENTS[exp['name']]['title'] + ' / ' + NAMES[w], '%.2f' % before['output_tps'],
                         '%.2f' % after['output_tps'], signed(change(before['output_tps'], after['output_tps'])),
                         '%.1f' % before['ttft_median_ms'], '%.1f' % after['ttft_median_ms']])
    table(rows, [160, 65, 65, 55, 80, 85])
    p('Interpret changes together with their SD, queue gauges and memory counters. A baseline recheck that moves substantially is a reason to qualify the effect size, not to discard a slower run. The three repetitions are warm runs in the same loaded server; model startup, preconditioning, quality checks and sampling are excluded from benchmark timers.')
    title('What this study establishes')
    for exp in experiments:
        base = exp['stages'][0]
        chosen = next(s for s in exp['stages'] if s['stage_id'] == exp['decision']['selected_stage'])
        pieces = []
        for w in EXPERIMENTS[exp['name']]['workloads']:
            before, after = base['workloads'][w], chosen['workloads'][w]
            pieces.append('%s: throughput %+.1f%%; TTFT %+.1f%%' %
                          (NAMES[w].lower(), change(before['output_tps'], after['output_tps']),
                           change(before['ttft_median_ms'], after['ttft_median_ms'])))
        p('<b>%s:</b> retained %s. %s. The stage tables also retain the TPOT tradeoffs.' %
          (EXPERIMENTS[exp['name']]['title'], chosen['stage_id'], '; '.join(pieces)))
    p('The small model, synthetic inputs and 40-task quality suite limit how far these results generalise. The request count is too small to establish tail-latency or production capacity.')
    if not hardware:
        p('The Windows laptop should repeat the same workload and stage comparisons against its own baseline after its hardware/backend setup is known. M1 and Windows absolute numbers must not be combined into one speedup claim.')
    title('Code and source evidence')
    if hardware:
        p('Windows evidence is under experiments/runs/' + run['run_id'] + '/. Each stage stores raw request timings in results/ and the device and layer split in logs/server.log. scripts/build_report.py assembles this PDF from the saved measurements.')
    else:
        p('Read scripts/stepwise.py in this order: experiment(), run_stage(), condition_slots(), then study.run_cell() and study.stream_request(). scripts/stepwise_report.py produces the journals, comparison CSVs and plots. scripts/build_report.py assembles this report from the saved measurements. Report generation does not run inference.')
    p('Primary technical reference: llama.cpp server documentation at pinned engine commit 103b19e9ffff215509c9066a128dfea86cf68069. Model source: Qwen/Qwen2.5-1.5B-Instruct-GGUF at revision 91cad51170dc346986eccefdc2dd33a9da36ead9. Course requirements motivate the baseline/profile/hypothesis/change/re-measure structure.')
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#647780'))
        platform = 'Windows Intel experiments' if hardware else 'Stepwise M1 experiments'
        canvas.drawString(42, 24, 'HPC Capstone | ' + platform + ' | ' + run['run_id'])
        canvas.drawRightString(568, 24, str(doc.page))
    SimpleDocTemplate(str(destination), pagesize=(612, 792),
                      leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=42,
                      title='LLM Serving Through Measured Changes').build(story, onFirstPage=footer, onLaterPages=footer)


def write_analysis(run_dir, run):
    if run['status'] != 'complete':
        raise SystemExit('Run is incomplete. Keep the partial evidence; do not publish it as a complete study.')
    directory = ROOT / 'output/stepwise' / run['run_id']
    (directory / 'figures').mkdir(parents=True, exist_ok=True)
    checked = audit(run_dir, run)
    (directory / 'audit.json').write_text(json.dumps(checked, indent=2) + '\n')
    comparisons = [r for e in run['experiments'] for r in transitions(e)]
    csv_output(directory / 'comparisons.csv', comparisons)
    stage_rows = []
    for exp in run['experiments']:
        for stage in exp['stages'] + [exp['reference_recheck']]:
            for w, s in stage['workloads'].items():
                stage_rows.append(dict(experiment=exp['name'], stage=stage['stage_id'], workload=w,
                                       precision=stage['config']['precision'], slots=stage['config']['slots'],
                                       cache_prompt=stage['config']['cache_prompt'], **s))
        figures(exp, directory / 'figures')
    csv_output(directory / 'stages.csv', stage_rows)
    journal(run['experiments'], directory / 'EXPERIMENT_JOURNAL.md', run)
    (directory / 'source_run.json').write_text(json.dumps({'run_directory': str(run_dir.relative_to(ROOT))}, indent=2) + '\n')
    return directory, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', nargs='?')
    args = parser.parse_args()
    run_dir = Path(args.run_directory).resolve() if args.run_directory else ROOT / json.loads((ROOT / 'experiments/latest.json').read_text())['run_directory']
    run = json.loads((run_dir / 'run.json').read_text())
    directory, checked = write_analysis(run_dir, run)
    print('Report directory:', directory)
    print('Audit:', {k: v for k, v in checked.items() if k != 'performance_sources'})


if __name__ == '__main__':
    main()
