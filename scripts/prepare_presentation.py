#!/usr/bin/env python3
"""Prepare slide content and speaker notes from the rehearsed report evidence."""
import json
from pathlib import Path
from evidence import load, audit_run_data, sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/presentation'
RUNS = {'Mac': ('m1-20261204-124235', 'm1-20261204-234907'),
        'Windows': ('win-20261204-164216', 'win-slots-20261205-004732')}


def main():
    runs = {}
    for platform, ids in RUNS.items():
        runs[platform] = []
        for run_id in ids:
            directory = ROOT / 'experiments/runs' / run_id
            run = load(directory / 'run.json')
            audit_run_data(directory, run, ROOT)
            runs[platform].append(run)
    for ref in load(ROOT / 'data/reference_reports.json'):
        if sha256(ROOT / ref['path']) != ref['sha256']:
            raise ValueError('A rehearsed source report changed: ' + ref['path'])
    def exp(platform, name, sweep=False):
        return next(e for e in runs[platform][1 if sweep else 0]['experiments'] if e['name'] == name)
    def metrics_table(stages, workload, labels):
        return [[('Long shared' if workload == 'long_shared' else 'Long unrelated'), 'Output tok/s', 'First token (s)', 'Token interval (ms)']] + [
            [label, '%.2f' % s['workloads'][workload]['output_tps'],
             '%.2f' % (s['workloads'][workload]['ttft_median_ms'] / 1000),
             '%.2f' % s['workloads'][workload]['tpot_median_ms']] for s, label in zip(stages, labels)]
    slides = []
    def add(kind, title, subtitle='', **kwargs):
        slides.append(dict(kind=kind, title=title, subtitle=subtitle, **kwargs))
    add('cover', 'High-Performance LLM\nInference and Serving',
        'HPC Capstone Project 2', authors=['Puru Dewan', 'GV Nikhil'], seconds=15, presenter='Puru Dewan',
        notes='We studied how quantisation, concurrent serving and prefix reuse change LLM inference on two laptops. Our focus is the reasoning behind each change and the latency costs that accompany throughput gains.',
        sources=['README.md', 'experiments/submission.json'])
    add('setup', 'Hardware and experiment controls',
        'Same Qwen2.5-1.5B model family and inputs on both systems', seconds=45, presenter='Puru Dewan',
        table=[['Recorded setup', 'Mac', 'Windows'], ['Host memory', 'M1, 8 GiB', 'i7-1355U, about 15.7 GiB'],
               ['Backend', 'Metal', 'Intel Iris Xe, Vulkan'], ['GPU allocation', '29 of 29 layers', '14 of 29 layers']],
        steps=['Baseline', 'Profile', 'Hypothesis', 'One change', 'Re-measure'],
        takeaway='128 or 1024 input tokens. 64 output tokens. Three repeats of 12 requests.',
        notes='The Mac has eight GiB of unified memory. Windows uses an Intel CPU and Iris Xe integrated graphics with more system RAM. The engine commit, model files and prompt arrays match. Windows offloads fourteen layers and the Mac offloads twenty-nine, so we compare these complete setups, rather than isolate an operating-system effect. Within each experiment we hold settings fixed, profile or inspect diagnostics, declare a hypothesis, change one setting and re-measure. We retain regressions. Each workload uses three repeats of twelve requests and sixty-four output tokens.',
        sources=['output/pdf/Mac_M1_Report.pdf, page 1', 'output/pdf/Windows_Intel_Report.pdf, page 1'])
    base = exp('Mac', 'quantization')['stages'][0]['workloads']['long_unique']
    add('baseline', 'FP16 baseline and profiling', 'Mac, one client, one slot, long unrelated input, reuse off',
        seconds=40, presenter='Puru Dewan',
        table=[['Baseline metric', 'Measured value'], ['Output throughput', '%.2f tokens/s' % base['output_tps']],
               ['Time to first token', '%.2f seconds' % (base['ttft_median_ms']/1000)],
               ['Time per output token', '%.2f ms' % base['tpot_median_ms']],
               ['Mean prompt processing', '%.2f seconds' % (base['engine_prompt_mean_ms']/1000)],
               ['Mean generation', '%.2f seconds' % (base['engine_decode_mean_ms']/1000)]],
        observation='Generation takes the larger measured phase interval.',
        hypothesis='Smaller weights may reduce generation cost.',
        takeaway='The CPU profile locates host waits on Metal. GPU bandwidth remains unmeasured.',
        notes='Prefill processes the input, while decode generates output tokens. TTFT includes queueing and prompt processing. TPOT describes the pace after the first token. On the long-input FP16 baseline, prompt processing averaged one point five eight seconds and generation averaged three point three nine seconds. These come from the engine timing fields across thirty-six requests. The separate CPU stack sample shows host waits for Metal completion. It does not prove a bandwidth limit. The larger generation interval and weight footprint motivate our first hypothesis: smaller weights may help.',
        sources=['output/pdf/Mac_M1_Report.pdf, page 5', 'experiments/runs/m1-20261204-124235/01_quantization/A0_fp16/stage_summary.json'])
    tech = {
        'quantization': {'name': 'quantisation', 'workload': 'long_unique', 'labels': ['FP16', 'Q4_K_M'],
                         'subtitle': 'One client, one slot. Weight precision is the changed setting.',
                         'takeaway': {'Mac': 'Generation improves, while first-token waiting grows.', 'Windows': 'Both throughput and first-token waiting improve.'}},
        'batching': {'name': 'concurrent serving', 'workload': 'long_unique', 'labels': ['1 slot', '4 slots'],
                     'subtitle': 'Four clients throughout. Q4_K_M, reuse off. Only active slots change.',
                     'takeaway': {'Mac': 'Earlier first tokens accompany slower individual streams.', 'Windows': 'Queue relief improves TTFT, while TPOT increases.'}},
        'cache': {'name': 'prefix reuse', 'workload': 'long_shared', 'labels': ['Reuse off', 'Reuse on'],
                  'subtitle': 'Four clients, four slots, Q4_K_M. Only prefix reuse changes.',
                  'takeaway': {'Mac': 'Shared prefixes benefit. The unrelated control does not.', 'Windows': 'Shared-prefix reuse helps here too.'}}
    }
    scripts = {
        ('Mac','quantization'): 'We keep the model, prompt lengths, output length, client load and serving slot fixed. We first try Q8 and then Q4. On long inputs Q4 raises throughput from twelve point eight seven to seventeen point two tokens per second. However, first-token latency grows from one point five eight to two point two three seconds. TPOT improves substantially. We select Q4 under our declared throughput objective, while retaining the first-token degradation. The separate forty-task sanity suite remains forty out of forty, which is a limited check rather than broad quality equivalence.',
        ('Mac','batching'): 'This experiment establishes a new baseline with four clients. One slot lets only one request run while the others queue. We change only the number of active slots to four. Long-input TTFT falls from thirteen point seven to four point one one seconds, and total throughput increases. But TPOT rises from roughly twenty-four to one hundred forty-three milliseconds. Each user starts sooner but receives later tokens more slowly. This is a shared-resource serving tradeoff. Four active slots do not mean four model copies or four GPUs.',
        ('Mac','cache'): 'Both configurations start with the same nine-hundred-sixty-token prefix primed into every slot outside timing. We enable reuse and verify the actual reused-token counts. Long shared inputs improve from nineteen point three nine to sixty-six point zero nine output tokens per second. First-token latency falls from four point one four to zero point six eight seconds. The unrelated control loses three point seven percent throughput, so caching is not a general benefit. All requests still generate sixty-four tokens. Nikhil will now show how the same comparisons behaved on Windows.',
        ('Windows','quantization'): 'Windows repeats the same precision changes with its CPU and Vulkan split fixed. On long inputs, throughput grows from six point two two to eleven point one four tokens per second. Unlike the Mac, first-token latency also improves, from four point five eight to three point two five seconds. This is why we measure each phase rather than assume quantisation has the same latency effect on every backend.',
        ('Windows','batching'): 'Windows also keeps four clients fixed and changes one active slot to four. Long-input TTFT falls from about twenty point four seven to six point zero two seconds. The sampled queue falls from three deferred requests to zero. TPOT rises from about forty to two hundred fifty-one milliseconds. The same earlier-start and slower-streaming tradeoff appears on a different hardware configuration.',
        ('Windows','cache'): 'Shared-prefix reuse helps Windows as well. Long shared-input throughput grows from eleven point seven four to twenty-seven point seven seven tokens per second. TTFT falls from five point eight nine to one point zero nine seconds. Both platforms report about nine-hundred-sixty-three reused prompt tokens for shared inputs and only three for unrelated inputs. The reusable computation matches, while the elapsed performance differs.'}
    for platform in ['Mac','Windows']:
        for name in ['quantization','batching','cache']:
            cfg=tech[name];all_stages=exp(platform,name)['stages'];chosen=[all_stages[0],all_stages[-1]]
            add('experiment',platform+' '+cfg['name'],cfg['subtitle'],seconds=(45 if name=='quantization' else 40) if platform=='Mac' else 25,
                presenter='Puru Dewan' if platform=='Mac' else 'GV Nikhil',
                figure='output/presentation/source_figures/'+platform.lower()+'_'+name+'.png',
                table=metrics_table(chosen,cfg['workload'],cfg['labels']), takeaway=cfg['takeaway'][platform],
                notes=scripts[(platform,name)], sources=[f'output/pdf/{"Mac_M1_Report.pdf" if platform=="Mac" else "Windows_Intel_Report.pdf"}, page {2 if name=="quantization" else 3 if name=="batching" else 4}',
                                                       'experiments/runs/'+runs[platform][0]['run_id']])
    windows_phases=exp('Windows','quantization')['stages']
    add('phase', 'An optimisation can shift the bottleneck', 'Mac chart above. Windows timings below. One client, long unrelated inputs.',
        seconds=40,presenter='GV Nikhil',figure='output/presentation/source_figures/mac_prefill_decode.png',
        table=[['Windows configuration','Mean prefill (s)','Mean decode (s)']]+[[s['config']['precision'].upper(),
               '%.2f'%(s['workloads']['long_unique']['engine_prompt_mean_ms']/1000),'%.2f'%(s['workloads']['long_unique']['engine_decode_mean_ms']/1000)] for s in [windows_phases[0],windows_phases[-1]]],
        takeaway='Q4 makes prefill the larger interval on both systems.',
        notes='This is the original Mac phase chart. Q4 reduces its generation interval from three point three nine to one point four eight seconds, but prompt processing grows from one point five eight to two point two three. Windows follows a different route: both phase intervals shrink, yet prefill still becomes the larger phase with Q4. This is a shift in the dominant measured phase for this input and output length. It does not establish a GPU roofline or isolate the contribution of memory bandwidth or kernels.',
        sources=['output/pdf/Mac_M1_Report.pdf, page 7','output/pdf/Windows_Intel_Report.pdf, page 7','output/analysis/phase_requests.csv'])
    win_slots=exp('Windows','batching',True)['stages']
    add('slots', 'One, two and four active slots', 'Mac sweep above, Windows long-input table below. Four clients, Q4_K_M, reuse off.',seconds=35,presenter='GV Nikhil',
        figure='output/presentation/source_figures/mac_slots.png',
        table=metrics_table(win_slots[1:],'long_unique',['Windows: 2 slots','Windows: 4 slots']),
        takeaway='Windows long-input throughput peaks at two slots, with substantial drift uncertainty.',
        notes='We add two slots and rerun both endpoints as a fresh experiment on each machine. The original Mac figure is above, and the Windows long-input values are below. Four slots give the lowest TTFT on both systems. Long-input throughput peaks at four slots on Mac and two on Windows. However, the Windows two-versus-four edge is only about six percent, similar to its later reference drift. The Mac two-slot throughput decline is also smaller than its reference drift. We record these differences without claiming a statistically established optimum.',
        sources=['output/pdf/Mac_M1_Report.pdf, page 9','output/pdf/Windows_Intel_Report.pdf, page 9','output/analysis/reference_checks.csv'])
    add('conclusion', 'Findings and limits', 'The useful configuration depends on workload and the latency objective.',seconds=40,presenter='GV Nikhil',
        table=[['Technique','Observed benefit','Cost or condition'],['Quantisation','Higher throughput','First-token latency varies by setup'],
               ['More active slots','Less queueing','Slower per-user streaming'],['Prefix reuse','Less repeated prompt work','Needs a substantial shared prefix']],
        statements=['Four runs, 1,440 primary requests and 192 reference rechecks.',
                    'Synthetic inputs and a small quality suite limit generalisation.',
                    'Different layer splits prevent an isolated operating-system claim.'],
        notes='Our contribution is a controlled evaluation using the engine implementations, rather than a custom attention kernel. Quantisation improves generation, but the first-token effect differs across systems. More slots improve initial waiting while increasing each user’s token interval. Prefix reuse pays off when enough prompt computation repeats. We preserve negative results and baseline drift. The model, synthetic prompts and forty-task suite limit generalisation. The hardware and backend split differ, so the observed Mac lead is a comparison of these complete setups. Thank you. We are ready for questions.',
        sources=['output/pdf/HPC_LLM_Inference_Report.pdf, pages 10–11','output/analysis/audit.json'])
    add('amdahl','Amdahl illustration','Backup. Mac curve and Windows bounds in the table. Prefill stays fixed.',backup=True,
        figure='output/presentation/source_figures/mac_amdahl.png',
        table=[['FP16 baseline','2x faster decode','Infinite-decode ceiling'],['Mac','1.52x','3.15x'],['Windows','1.38x','2.24x']],
        takeaway='Actual Q4 changes both phases, so this curve is not a Q4 speedup prediction.',
        notes='Use S=(P+D)/(P+D/k). P is prompt time and D is generation time. These are engine phase sums from one-client long-input baselines. They omit other request overhead. The original Mac chart illustrates a partial-program acceleration ceiling. Actual Q4 changes both P and D. Serving slots share fixed hardware, so slot count is not processor count for an Amdahl or Gustafson scaling fit.',
        sources=['output/pdf/Mac_M1_Report.pdf, page 8','output/pdf/Windows_Intel_Report.pdf, page 8','https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#scaling-of-workloads'])
    add('phase','Windows prefill and decode','Backup. One client, one slot, 1024 input tokens and 64 output tokens.',backup=True,
        figure='output/presentation/source_figures/windows_prefill_decode.png',
        table=[['Configuration','Prefill (s)','Decode (s)'],['FP16','4.61','5.70'],['Q4_K_M','3.25','2.48']],
        takeaway='Both phases shrink, while prefill becomes the larger phase.',
        notes='This is the original Windows phase figure. These are mean engine intervals over all thirty-six requests, distinct from the mean run medians used for client TTFT and TPOT. The larger phase changes from decode to prefill for this workload. Backend kernels and hybrid execution are plausible contributors, but the timings cannot isolate their individual effects.',
        sources=['output/pdf/Windows_Intel_Report.pdf, page 7','output/analysis/phase_requests.csv'])
    add('slots','Windows slot follow-up','Backup. Four clients, Q4_K_M and reuse off at every slot count.',backup=True,
        figure='output/presentation/source_figures/windows_slots.png',table=metrics_table(win_slots,'long_unique',['1 slot','2 slots','4 slots']),
        takeaway='Four slots minimise first-token waiting. Two have the observed long-input throughput peak.',
        notes='Windows long-input throughput is 9.63, 11.12 and 10.50 tokens per second at one, two and four slots. TTFT falls as the queue shrinks, while TPOT rises. The cross-workload throughput score selects four slots because short-input throughput improves more. The long-input two-slot edge is about six percent and the one-slot reference drift is 6.2 percent. This is an observed tradeoff under the declared objective, not a proven universal optimum.',
        sources=['output/pdf/Windows_Intel_Report.pdf, page 9','output/analysis/reference_checks.csv'])
    add('diagnostics','Profiling and measurement limits','Backup. The diagnostic quantities differ across platforms.',backup=True,
        table=[['Measurement','Mac','Windows'],['Host diagnostic','CPU stack samples','Thread CPU-time deltas'],['Memory sample','Process RSS and system VM','Process working set'],
               ['GPU allocation','29/29, Metal','14/29, Vulkan plus CPU'],['GPU hardware counters','Not collected','Not collected']],
        statements=['120 diagnostic requests remain outside primary timing results.',
                    'System-wide paging cannot isolate one process.',
                    'Reference rechecks reveal drift and do not eliminate it.'],
        notes='Mac stack samples show host waits on Metal command completion. Windows CPU-time deltas describe host activity over a separate approximately five-second window and do not identify call stacks. Neither establishes bandwidth or occupancy. The original Windows psutil and driver versions were not recorded. Memory accounting differs and RSS is not total physical GPU memory. These limits explain why we keep causal interpretations qualified.',
        sources=['output/pdf/HPC_LLM_Inference_Report.pdf, pages 9–10','output/analysis/audit.json'])
    add('definitions','Metric definitions and reproducibility','Backup. Client streaming metrics and engine phase intervals answer different questions.',backup=True,
        table=[['Metric','Calculation'],['TTFT','First token time minus request-send start'],['TPOT','(Last token time - first token time) / (output tokens - 1)'],
               ['Aggregate output tokens/s','All successful output tokens divided by workload wall time'],['Engine phase intervals','Final response prompt_ms and predicted_ms']],
        statements=['The client counts token IDs, rather than streaming event chunks.',
                    'The report builder audits all four runs and recomputes the metrics.',
                    'Rebuild with scripts/build_report.py. Raw results remain versioned.'],
        notes='A streaming event can contain multiple token IDs, so event count is not token count. TPOT uses the interval between first and last token divided by sixty-three for a sixty-four-token output. Aggregate throughput includes all requests within the workload’s wall duration. The model and engine dependencies are pinned. The forty-task quality suite uses natural stopping and runs outside the synthetic performance benchmark. Model startup and cache priming are excluded from benchmark timing.',
        sources=['scripts/study.py','scripts/evidence.py','scripts/build_report.py','output/pdf/HPC_LLM_Inference_Report.pdf, page 2'])
    for i, slide in enumerate(slides,1):
        slide['number']=i
        if 'figure' in slide: slide['figure_sha256']=sha256(ROOT/slide['figure'])
    primary=[s for s in slides if not s.get('backup')]
    content={'authors':['Puru Dewan','GV Nikhil'],'primary_slides':len(primary),'backup_slides':len(slides)-len(primary),
             'target_speech_seconds':sum(s['seconds'] for s in primary),'slides':slides}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'deck_content.json').write_text(json.dumps(content,indent=2,ensure_ascii=False)+'\n')
    lines=['# Speaker notes and timing','','Puru Dewan and GV Nikhil','','The main talk is about seven minutes. Slides 13–17 are backup material for questions.','']
    elapsed=0
    for slide in slides:
        lines += ['## Slide %d: %s'%(slide['number'],slide['title'].replace('\n',' ')),'']
        if not slide.get('backup'):
            start='%d:%02d'%(elapsed//60,elapsed%60);elapsed+=slide['seconds'];end='%d:%02d'%(elapsed//60,elapsed%60)
            lines += [f"Presenter: {slide['presenter']}. Suggested interval: {start}–{end}.",'']
        else: lines += ['Backup slide.','']
        lines += [slide['notes'],'','Sources: '+ '; '.join(slide['sources']), '']
    (OUT/'SPEAKER_NOTES.md').write_text('\n'.join(lines))
    print('Main slides:',len(primary),'| backup slides:',len(slides)-len(primary),'| target seconds:',content['target_speech_seconds'])


if __name__ == '__main__':main()
