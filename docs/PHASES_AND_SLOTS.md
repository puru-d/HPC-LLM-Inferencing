# Prefill, decode and the one/two/four-slot follow-up

The final report combines the main three experiments, their saved one-client phase timings, an Amdahl illustration and a fresh serving-slot comparison. It is a single eleven-page cross-platform PDF; the Mac and Windows main/follow-up measurements remain separate.

## Where did 1.58 seconds and 3.39 seconds come from?

llama.cpp includes a `timings` object in the final event of each streamed `/completion` response. `study.stream_request()` saves that event as `requests[i].final`. Two engine-reported fields are:

```text
requests[i].final.timings.prompt_ms       Prompt-processing interval, milliseconds
requests[i].final.timings.predicted_ms    Generation interval, milliseconds
```

For example, the first FP16 long-input request in [repetition 1](../experiments/runs/m1-20261204-124235/01_quantization/A0_fp16/results/A0_fp16_long_unique_c1_r1.json) has `prompt_ms = 1574.448` and `predicted_ms = 3383.115`. These are one request's measurements, not the final averages.

We use every request from all three FP16 long-input repetitions: 12 requests per repetition, 36 requests total. Average each field across those 36 requests and divide by 1000:

```text
Mean prompt processing = 1579.941611... ms / 1000 = 1.579942 s
Mean generation        = 3389.408750... ms / 1000 = 3.389409 s
```

The aggregates were already saved under `workloads.long_unique.engine_prompt_mean_ms` and `engine_decode_mean_ms` in [the FP16 stage summary](../experiments/runs/m1-20261204-124235/01_quantization/A0_fp16/stage_summary.json). They appear on page 7 of the final report, in the phase analysis, and on page 9 in the profiling table. `stepwise.summarise()` computes them; `build_report.phase_data()` independently recomputes them from raw requests for the phase chart.

Recompute them without starting the model:

```sh
/usr/bin/python3 - <<'PY'
import json, statistics
from pathlib import Path
directory = Path('experiments/runs/m1-20261204-124235/01_quantization/A0_fp16/results')
rows = [r for p in sorted(directory.glob('*_long_unique_c1_r*.json'))
        for r in json.loads(p.read_text())['requests']]
print('Requests:', len(rows))
for key in ['prompt_ms', 'predicted_ms']:
    print(key, statistics.mean(r['final']['timings'][key] for r in rows) / 1000, 'seconds')
PY
```

## What does the chart establish?

| Long-input, one-client configuration | Prompt processing | Generation |
| --- | ---: | ---: |
| FP16, one slot, reuse off | 1.580 s | 3.389 s |
| Q4_K_M, one slot, reuse off | 2.233 s | 1.484 s |

On the Mac, Q4 improves generation but makes prompt processing slower. The larger engine-measured phase changes from generation to prompt processing. **An optimisation can shift the bottleneck rather than improve every part of inference.** Windows reduced both phase durations and also shifted the larger phase from decode to prefill. These conclusions are specific to the measured model, configurations and 1024-input/64-output workload. It does not prove a hardware compute or bandwidth limit.

TTFT and engine prompt time are different measurements. TTFT starts before the client sends the request and ends when it receives the first token. It includes queueing, prompt processing and first-token delivery. TPOT measures subsequent streamed-token pacing. Engine timings come from the server; their sum is not exactly client-observed end-to-end latency. Concurrent requests have overlapping phase intervals, so we use the one-client experiment for the phase-sum chart.

## A short Amdahl illustration

Let `P = 1.579942 s` and `D = 3.389409 s`. If generation alone accelerated by a factor `k` while prompt processing stayed unchanged:

```text
Hypothetical phase-sum speedup = (P + D) / (P + D/k)
At k = 2: approximately 1.52x, rather than 2x.
Even if generation became instantaneous: approximately 3.15x.
```

These are hypothetical phase-sum estimates. Request overhead is omitted. Actual Q4 changes both phases, so the illustration is not a Q4 speedup prediction. Serving slots are not processors; fitting a processor-count Amdahl or Gustafson curve to slot counts would confuse shared-resource scheduling with extra hardware.

## Fresh one/two/four-slot experiment

Four was initially a manageable test point, not a measured optimum. The extension asks whether two slots provide an intermediate tradeoff.

| Setting | Fixed or changed? |
| --- | --- |
| Model | Qwen2.5-1.5B-Instruct, Q4_K_M, fixed |
| Concurrent clients | Four, fixed |
| Prefix reuse | Off, fixed |
| Active server slots | One -> two -> four, the only changed server setting |
| Total context budget | 8192 token positions, fixed |
| Context capacity per slot | 8192 -> 4096 -> 2048, a consequence of partitioning the fixed budget |
| Input and output | Same 128/1024-token arrays, 64 output tokens |
| Repetitions | Three per workload per stage; 12 requests each |

All three slot counts fit the prompts. They share one model process and the same GPU. More clients are a different experiment from more slots.

The slot sweep reruns both endpoints as well as two slots, with a separate quality sanity check and platform diagnostic at every stage: Mac stack samples or Windows thread CPU-time deltas. It repeats the initial one-slot reference once at the end. The old and fresh slot results are not pooled or compared as a speedup.

The predeclared selection objective remains equal-weight geometric throughput improvement across short and long workloads, subject to the small quality gate. TTFT, TPOT, queues, negative changes and reference drift remain visible. There is no predeclared winner and no universal optimum claim.

```sh
# Starts local inference; writes a new run and preserves experiments/latest.json.
/usr/bin/python3 scripts/stepwise.py run --experiment batching --precision q4_k_m --slot-sweep

# Analysis only; uses experiments/latest-slot-sweep.json, with no new inference.
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/build_report.py
```

Per-run journals, signed comparisons, measurements and audits are under `output/stepwise/<run-id>/`. Consolidated comparisons, phase means and all 144 phase-source requests are under `output/analysis/`; combined charts are under `output/figures/`. `experiments/submission.json` links all four runs and the final report. The final PDF is `output/pdf/HPC_LLM_Inference_Report.pdf`.
