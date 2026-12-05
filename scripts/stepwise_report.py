#!/usr/bin/env python3
"""Read one completed stepwise run and explain each configuration transition."""
import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from stepwise import require_one_change, EXPERIMENTS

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
    from evidence import audit_run_data
    return audit_run_data(run_dir, run, ROOT)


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
              'Profiles are separate diagnostics: Mac CPU stack samples or Windows per-thread CPU time. Neither measures GPU bandwidth. Queue gauges are sampled and can miss brief peaks. RSS is not unique physical GPU memory. Paging counters are system-wide logical page counts. Stages are ordered; baseline rechecks expose some drift but do not eliminate ordering or background-load confounding. Three repetitions and the small quality suite do not establish production SLOs or broad quality equivalence.', '']
    destination.write_text('\n'.join(lines))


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
