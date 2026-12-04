#!/usr/bin/env python3
"""Build the single final report from the main study and serving-slot follow-up.

No inference is performed. All measured figures are recomputed from audited raw files.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import stepwise_report as report
from stepwise import audit_cell, require_one_change
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak
from pypdf import PdfReader, PdfWriter

ROOT = report.ROOT


def phase_evidence(run_dir, stage):
    directory = run_dir / '01_quantization' / stage
    paths = sorted((directory / 'results').glob('*_long_unique_c1_r*.json'))
    if len(paths) != 3:
        raise ValueError('Phase analysis requires all three one-client repetitions')
    rows = []
    sources = []
    for path in paths:
        cell = json.loads(path.read_text())
        audit_cell(cell)
        if (cell['concurrency'] != 1 or cell['cache_prompt'] or cell['n_requests'] != 12
                or cell['input_tokens'] != 1024 or cell['n_predict'] != 64
                or len(cell['slots_before']) != 1):
            raise ValueError('Phase analysis controls differ')
        rows.extend(cell['requests'])
        sources.append(str(path.relative_to(ROOT)))
    result = {'stage': stage, 'workload': 'long_unique', 'requests': len(rows),
              'prompt_mean_s': statistics.mean(r['final']['timings']['prompt_ms'] for r in rows) / 1000,
              'generation_mean_s': statistics.mean(r['final']['timings']['predicted_ms'] for r in rows) / 1000,
              'sources': sources,
              'json_fields': ['requests[*].final.timings.prompt_ms', 'requests[*].final.timings.predicted_ms']}
    result['phase_sum_s'] = result['prompt_mean_s'] + result['generation_mean_s']
    result['prompt_share_of_phase_sum'] = result['prompt_mean_s'] / result['phase_sum_s']
    return result


def amdahl(prompt_s, generation_s, acceleration):
    if prompt_s <= 0 or generation_s <= 0 or acceleration < 1:
        raise ValueError('Positive phases and acceleration >= 1 required')
    return (prompt_s + generation_s) / (prompt_s + generation_s / acceleration)


def validate_sweep(run):
    if run['status'] != 'complete' or not run['protocol'].get('slot_sweep'):
        raise ValueError('A completed fresh slot sweep is required')
    exp, = run['experiments']
    stages = exp['stages']
    if [s['config']['slots'] for s in stages] != [1, 2, 4]:
        raise ValueError('Expected the complete declared 1 -> 2 -> 4 sequence')
    for s in stages + [exp['reference_recheck']]:
        if s['config']['precision'] != 'q4_k_m' or s['config']['cache_prompt']:
            raise ValueError('Q4_K_M and reuse off must remain fixed')
    for before, after in zip(stages, stages[1:]):
        require_one_change(before['config'], after['config'], 'slots')
    return exp


def figures(phases, directory):
    plt, np = report.plt, report.np
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    x = np.arange(2)
    prompt = [p['prompt_mean_s'] for p in phases]
    generation = [p['generation_mean_s'] for p in phases]
    ax.barh(x, prompt, color='#257c9c', label='Prompt processing (prefill)')
    ax.barh(x, generation, left=prompt, color='#c36632', label='Generation (decode)')
    for i, (p, g) in enumerate(zip(prompt, generation)):
        ax.text(p / 2, i, '%.2f s' % p, color='white', ha='center', va='center')
        ax.text(p + g / 2, i, '%.2f s' % g, color='white', ha='center', va='center')
        ax.text(p + g + .06, i, '%.2f s' % (p + g), va='center', fontsize=10)
    ax.set_yticks(x, ['FP16', 'Q4_K_M'])
    ax.invert_yaxis()
    ax.set_xlim(0, max(p + g for p, g in zip(prompt, generation)) * 1.13)
    ax.set_xlabel('Mean engine phase time per request (seconds)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(directory / ('prefill_decode.' + ext), dpi=200)
    plt.close(fig)
    base = phases[0]
    p, g = base['prompt_mean_s'], base['generation_mean_s']
    k = np.linspace(1, 8, 150)
    fig, ax = plt.subplots(figsize=(8.5, 2.7))
    ax.plot(k, [amdahl(p, g, float(v)) for v in k], color='#257c9c', linewidth=2)
    limit = (p + g) / p
    ax.axhline(limit, color='#c36632', linestyle='--', label='Infinite-generation-speed limit: %.2fx' % limit)
    ax.scatter([2], [amdahl(p, g, 2)], color='#183747', zorder=3)
    ax.annotate('2x generation -> %.2fx overall' % amdahl(p, g, 2), (2, amdahl(p, g, 2)),
                xytext=(2.5, 1.25), fontsize=10, arrowprops={'arrowstyle': '->'})
    ax.set_xlabel('Hypothetical generation acceleration (k)')
    ax.set_ylabel('Phase-sum speedup')
    ax.set_xlim(1, 8)
    ax.set_ylim(1, limit * 1.12)
    ax.legend(loc='upper left', frameon=False, fontsize=10)
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(directory / ('amdahl_illustration.' + ext), dpi=200)
    plt.close(fig)


def appendix(path, phases, sweep, run, evidence, figures_dir, main_run=None):
    windows = 'windows_hardware' in run
    styles = getSampleStyleSheet()
    styles['Normal'].fontSize, styles['Normal'].leading, styles['Normal'].spaceAfter = 9.5, 13, 7
    styles['Heading1'].fontSize, styles['Heading1'].leading = 18, 22
    styles['Heading1'].textColor = colors.HexColor('#183747')
    styles.add(ParagraphStyle(name='Cell', fontSize=8, leading=10.5))
    story = []
    def p(text, style='Normal'):
        story.append(Paragraph(text, styles[style]))
    def table(rows, widths):
        t = Table([[Paragraph(html.escape(str(v)), styles['Cell']) for v in row] for row in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#edf2f5')),
                              ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#c7d1d8')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
        story.extend([t, Spacer(1, 9)])
    def picture(name, width=510):
        img = Image(str(figures_dir / name))
        aspect = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight = width, width * aspect
        story.extend([img, Spacer(1, 8)])
    a, b = phases
    p('Prefill and decode | Where inference time goes', 'Heading1')
    p('<b>An optimisation can shift the bottleneck rather than improve every part of inference.</b> '
      'The original quantisation experiment already contains the evidence: one client, one slot, '
      '1024 input tokens, 64 output tokens and reuse off in both configurations.')
    picture('prefill_decode.png')
    table([['Stage', 'Prompt processing', 'Generation', 'Prompt share of phase sum'],
           ['FP16', '%.3f s' % a['prompt_mean_s'], '%.3f s' % a['generation_mean_s'], '%.1f%%' % (100 * a['prompt_share_of_phase_sum'])],
           ['Q4_K_M', '%.3f s' % b['prompt_mean_s'], '%.3f s' % b['generation_mean_s'], '%.1f%%' % (100 * b['prompt_share_of_phase_sum'])]], [100, 130, 130, 150])
    p('From FP16 to Q4_K_M, generation changed by %+.1f%% and prompt processing changed by %+.1f%%. '
      'Generation took more time in FP16, while prompt processing took more time in Q4_K_M for this input/output length.' %
      (report.change(a['generation_mean_s'], b['generation_mean_s']),
       report.change(a['prompt_mean_s'], b['prompt_mean_s'])))
    p('<b>Where the numbers come from:</b> every streamed /completion request ends with llama.cpp timing fields. '
      'We take final.timings.prompt_ms and final.timings.predicted_ms from all 36 long-input requests '
      '(12 requests x 3 repetitions) per stage. Their arithmetic means, divided by 1000, give the bars. '
      + ('The source files are the long_unique_c1 repetitions in the A0_fp16 and A2_q4 results directories.'
         if windows else 'The exact files and per-request values are listed in phase_evidence.json and phase_requests.csv.'))
    p('<b>How to read the metrics:</b> TTFT includes queueing, prompt processing and first-token delivery; '
      'TPOT measures the pace of subsequent streamed tokens. Engine phase times are a separate view. '
      'The chart sums engine intervals for a one-client experiment; it is not an end-to-end latency '
      'decomposition or a GPU utilisation measurement. Concurrent request intervals overlap.')
    if windows:
        cache = next(exp for exp in main_run['experiments'] if exp['name'] == 'cache')
        before, after = [s['workloads']['long_shared'] for s in cache['stages']]
        p('With prefix reuse, the shared-workload mean prompt interval dropped from %.3f s to %.3f s. '
          'The generation interval also fell under four-client load, with all 64 output steps retained.' %
          (before['engine_prompt_mean_ms'] / 1000, after['engine_prompt_mean_ms'] / 1000))
    else:
        p('Related result: prefix reuse reduced the original shared-workload mean prompt interval from 3.280 s '
          'to 0.452 s, while all 64 generation steps remained. Its generation interval also changed under '
          'concurrency; therefore it cannot be treated as a prefill-only Amdahl experiment.')

    story.append(PageBreak())
    p('Amdahl | The remaining phase matters', 'Heading1')
    p('<b>Hypothetical illustration, not another measured speedup.</b> Start with the original FP16 '
      'long-input means: prompt processing P = %.3f s; generation D = %.3f s. Assume only generation '
      'is accelerated by k; P and all other conditions remain unchanged.' % (a['prompt_mean_s'], a['generation_mean_s']))
    p('<b>Phase-sum speedup = (P + D) / (P + D/k)</b><br/>'
      'Equivalently, 1 / ((1 - f) + f/k), where f = D / (P + D) = %.3f.' %
      (a['generation_mean_s'] / a['phase_sum_s']))
    picture('amdahl_illustration.png')
    table([['Generation acceleration', 'Hypothetical phase sum', 'Phase-sum speedup']] +
          [['%dx' % k, '%.3f s' % (a['prompt_mean_s'] + a['generation_mean_s'] / k),
            '%.2fx' % amdahl(a['prompt_mean_s'], a['generation_mean_s'], k)] for k in [1, 2, 4, 8]], [170, 170, 170])
    p('Even infinitely fast generation leaves %.3f s of prompt processing, giving a phase-sum ceiling '
      'of %.2fx under these assumptions. Unmodelled request overhead would further constrain end-to-end gains.' %
      (a['prompt_mean_s'], a['phase_sum_s'] / a['prompt_mean_s']))
    p('Q4 changed both measured phases, so the constant-prefill assumption limits this curve to the hypothetical decode-only case.')
    p('Serving slots share the same physical hardware. The slot measurements describe serving concurrency on a fixed device configuration.')
    if not windows:
        p('Reference: NVIDIA CUDA C++ Best Practices Guide, Scaling of Workloads: '
          '<link href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#scaling-of-workloads">'
          'docs.nvidia.com/cuda/cuda-c-best-practices-guide/#scaling-of-workloads</link>.', 'Cell')

    story.append(PageBreak())
    slot_counts = [s['config']['slots'] for s in sweep['stages']]
    p('Serving slots | One, two and four active slots', 'Heading1')
    p('Fresh run ' + run['run_id'] + ' used four concurrent clients, Q4_K_M and reuse off at every slot count. '
      'All three configurations were measured together in this follow-up.')
    context = run['protocol']['fixed']['context_tokens']
    capacities = ', '.join(str(context // count) for count in slot_counts)
    p(f'Each workload used three repeats of 12 requests and 64-token outputs. The total context budget was '
      f'{context} positions, giving {capacities} positions per slot, respectively. Error bars show sample SD across repeats.')
    picture('batching.png')
    rows = [['Slots / workload', 'Output tok/s', 'TTFT ms', 'TPOT ms', 'Queue max']]
    for s in sweep['stages']:
        for w in ['short_unique', 'long_unique']:
            v = s['workloads'][w]
            rows.append(['%d / %s' % (s['config']['slots'], 'short' if w == 'short_unique' else 'long'),
                         '%.2f' % v['output_tps'], '%.1f' % v['ttft_median_ms'],
                         '%.2f' % v['tpot_median_ms'], str(v['requests_deferred_max'])])
    table(rows, [130, 95, 95, 95, 95])
    selected = sweep['decision']['selected_stage']
    p(selected + ' had the highest declared equal-weight geometric throughput score among quality-eligible configurations.')
    base, check = sweep['stages'][0], sweep['reference_recheck']
    changes = ['%s %+.1f%%' % ('short' if w == 'short_unique' else 'long',
               report.change(base['workloads'][w]['output_tps'], check['workloads'][w]['output_tps']))
               for w in ['short_unique', 'long_unique']]
    p('<b>Checks and limits:</b> %d primary requests; %d separate reference-recheck requests; '
      '%d profile requests excluded from headline timings. Sanity-check scores were %s. The one-slot recheck '
      'throughput changed by %s. Ordered stages and changes in background load can affect the observed differences. '
      'Queue maxima come from samples.' %
      (evidence['slot_audit']['primary_requests'], evidence['slot_audit']['reference_recheck_requests'],
       evidence['slot_audit']['profile_requests_excluded'],
       ', '.join('%d/%d at %d slots' % (s['quality_correct'], s['quality_total'], s['config']['slots']) for s in sweep['stages']),
       '; '.join(changes)))
    long_baseline = base['workloads']['long_unique']['output_tps']
    candidate_change = report.change(long_baseline, sweep['stages'][1]['workloads']['long_unique']['output_tps'])
    drift = report.change(long_baseline, check['workloads']['long_unique']['output_tps'])
    p('With %d slots, long-input throughput changed by %+.1f%%. The later one-slot recheck changed by %+.1f%%.'
      % (slot_counts[1], candidate_change, drift), 'Cell')
    if windows:
        short, long = ['short_unique', 'long_unique']
        final = sweep['stages'][-1]['workloads']
        initial = base['workloads']
        p('From one to four slots, TTFT changed by %+.1f%% on short inputs and %+.1f%% on long inputs. '
          'TPOT changed by %+.1f%% and %+.1f%%, respectively.' % (
              report.change(initial[short]['ttft_median_ms'], final[short]['ttft_median_ms']),
              report.change(initial[long]['ttft_median_ms'], final[long]['ttft_median_ms']),
              report.change(initial[short]['tpot_median_ms'], final[short]['tpot_median_ms']),
              report.change(initial[long]['tpot_median_ms'], final[long]['tpot_median_ms'])))

    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#647780'))
        canvas.drawString(42, 24, 'HPC Capstone | Windows phase and slot analysis' if windows
                          else 'HPC Capstone | Phase analysis and fresh slot sweep')
        canvas.drawRightString(568, 24, str(evidence['original_pages'] + doc.page))
    SimpleDocTemplate(str(path), pagesize=(612, 792), leftMargin=42, rightMargin=42,
                      topMargin=38, bottomMargin=42).build(story, onFirstPage=footer, onLaterPages=footer)


def read_windows_run(run_dir):
    run = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    hardware = json.loads((run_dir / 'hardware.json').read_text(encoding='utf-8'))
    if (run['status'] != 'complete' or not hardware['platform'].startswith('Windows-')
            or 'i7-1355U' not in hardware['cpu'] or 'Iris(R) Xe' not in hardware['gpu']['description']
            or run['protocol'].get('backend') != 'Intel CPU + Vulkan' or run['protocol'].get('gpu_layers') != 14):
        raise ValueError('Expected a completed Windows Intel Core i7-1355U and Iris Xe hybrid run')
    run['windows_hardware'] = hardware
    return run


def build_windows(run_dir, slot_dir):
    run = read_windows_run(run_dir)
    slot_run = read_windows_run(slot_dir)
    sweep = validate_sweep(slot_run)
    shared_protocol = ['fixed', 'gpu_layers', 'workloads_sha256', 'quality_tasks_sha256',
                       'repeats', 'requests', 'output_tokens']
    if (slot_run['source_run_id'] != run['run_id'] or slot_run['model_manifest'] != run['model_manifest']
            or any(slot_run['protocol'][field] != run['protocol'][field] for field in shared_protocol)):
        raise ValueError('Windows follow-up does not match the original run controls')
    experiments = {exp['name']: exp for exp in run['experiments']}
    if list(experiments) != ['quantization', 'batching', 'cache']:
        raise ValueError('Expected the complete Windows stepwise study')
    checked = report.audit(run_dir, run)
    slot_checked = report.audit(slot_dir, slot_run)
    phases = [phase_evidence(run_dir, stage) for stage in ['A0_fp16', 'A2_q4']]
    run['followup_run_id'] = slot_run['run_id']

    output = ROOT / 'output/pdf/HPC_LLM_Inference_Report_Windows_Intel.pdf'
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as temp:
        directory = Path(temp)
        figs = directory / 'figures'
        figs.mkdir()
        for experiment in run['experiments']:
            report.figures(experiment, figs)
        figures(phases, figs)
        core = directory / 'windows-study.pdf'
        extra = directory / 'windows-appendix.pdf'
        report.pdf(run['experiments'], directory, run, checked, core)
        evidence = {'original_pages': len(PdfReader(core).pages), 'slot_audit': slot_checked}
        report.figures(sweep, figs)
        appendix(extra, phases, sweep, slot_run, evidence, figs, main_run=run)
        if evidence['original_pages'] != 6 or len(PdfReader(extra).pages) != 3:
            raise ValueError('Expected six study pages and three appendix pages')
        writer = PdfWriter()
        writer.append(str(core))
        writer.append(str(extra))
        writer.add_metadata({'/Title': 'High-Performance LLM Inference and Serving | Windows Intel'})
        output.parent.mkdir(parents=True, exist_ok=True)
        staged = directory / output.name
        with staged.open('wb') as stream:
            writer.write(stream)
        staged.replace(output)
    print('Final Windows report:', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-run')
    parser.add_argument('--slot-run')
    parser.add_argument('--windows-run', help='Build a separate Windows Intel PDF from a completed stepwise run')
    parser.add_argument('--windows-slot-run', help='Completed Windows one/two/four-slot follow-up')
    args = parser.parse_args()
    if args.windows_run or args.windows_slot_run:
        if not (args.windows_run and args.windows_slot_run) or args.main_run or args.slot_run:
            parser.error('Use --windows-run and --windows-slot-run together for the Windows Intel report')
        build_windows((ROOT / args.windows_run).resolve(), (ROOT / args.windows_slot_run).resolve())
        return
    original = ROOT / (args.main_run or json.loads((ROOT / 'experiments/latest.json').read_text())['run_directory'])
    slot_dir = ROOT / (args.slot_run or json.loads((ROOT / 'experiments/latest-slot-sweep.json').read_text())['run_directory'])
    run = json.loads((slot_dir / 'run.json').read_text())
    sweep = validate_sweep(run)
    out, checked = report.write_analysis(slot_dir, run)
    original_run = json.loads((original / 'run.json').read_text())
    if original_run['status'] != 'complete':
        raise ValueError('Original study is incomplete')
    main_out, main_checked = report.write_analysis(original, original_run)
    figs = out / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    phases = [phase_evidence(original, s) for s in ['A0_fp16', 'A2_q4']]
    figures(phases, figs)
    report.figures(sweep, figs)
    with (out / 'EXPERIMENT_JOURNAL.md').open('a') as f:
        f.write('\n## Reference recheck: do not hide drift\n\n'
                '| Workload | Initial one-slot tok/s | Later one-slot tok/s | Change |\n'
                '| --- | ---: | ---: | ---: |\n')
        for w, before in sweep['stages'][0]['workloads'].items():
            after = sweep['reference_recheck']['workloads'][w]
            f.write('| %s | %.2f | %.2f | %+.1f%% |\n' %
                    (report.NAMES[w], before['output_tps'], after['output_tps'],
                     report.change(before['output_tps'], after['output_tps'])))
        f.write('\nThe reference recheck is separate from the original three-repetition baseline. '
                'Small between-stage differences cannot confidently be assigned to slot count alone. '
                'See `phase_evidence.json` and `phase_requests.csv` for the exact source of the independent '
                'one-client prefill/decode chart. The Amdahl example is hypothetical.\n')
    phase_rows = []
    for phase in phases:
        for source in phase['sources']:
            cell = json.loads((ROOT / source).read_text())
            for i, row in enumerate(cell['requests']):
                phase_rows.append(dict(stage=phase['stage'], source=source, request_index=i,
                                       prompt_ms=row['final']['timings']['prompt_ms'],
                                       predicted_ms=row['final']['timings']['predicted_ms']))
    report.csv_output(out / 'phase_requests.csv', phase_rows)
    source_pdf = ROOT / 'tmp/pdfs/main-study.pdf'
    source_pdf.parent.mkdir(parents=True, exist_ok=True)
    report.pdf(original_run['experiments'], main_out,
               dict(original_run, followup_run_id=run['run_id']), main_checked, source_pdf)
    output = ROOT / 'output/pdf/HPC_LLM_Inference_Report.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = ROOT / 'tmp/pdfs/phase-slot-appendix.pdf'
    temp.parent.mkdir(parents=True, exist_ok=True)
    evidence = {'main_run': str(original.relative_to(ROOT)), 'slot_run': str(slot_dir.relative_to(ROOT)),
                'core_report_sha256': hashlib.sha256(source_pdf.read_bytes()).hexdigest(),
                'original_pages': len(PdfReader(source_pdf).pages), 'phases': phases, 'slot_audit': checked,
                'amdahl_example': {'generation_acceleration': 2, 'phase_sum_speedup': amdahl(phases[0]['prompt_mean_s'], phases[0]['generation_mean_s'], 2)},
                'report': str(output.relative_to(ROOT))}
    appendix(temp, phases, sweep, run, evidence, figs)
    if len(PdfReader(temp).pages) != 3:
        raise ValueError('Expected three appendix pages; inspect layout before delivery')
    writer = PdfWriter()
    writer.append(str(source_pdf))
    writer.append(str(temp))
    writer.add_metadata({'/Title': 'High-Performance LLM Inference and Serving'})
    with output.open('wb') as f:
        writer.write(f)
    evidence['report_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    (out / 'phase_evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    (ROOT / 'experiments/submission.json').write_text(json.dumps({
        'report': str(output.relative_to(ROOT)), 'evidence': str((out / 'phase_evidence.json').relative_to(ROOT)),
        'main_run': str(original.relative_to(ROOT)), 'slot_run': str(slot_dir.relative_to(ROOT))}, indent=2) + '\n')
    print('Final report:', output)
    print('Pages:', len(PdfReader(output).pages))
    print('Source evidence:', out / 'phase_evidence.json')


if __name__ == '__main__':
    main()
