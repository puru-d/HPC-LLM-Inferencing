# High-Performance LLM Inference and Serving

HPC Capstone Project 2: quantisation, concurrent serving and prefix reuse on an Apple M1 MacBook Air with 8 GB unified memory. The model is Qwen2.5-1.5B-Instruct, served locally by llama.cpp with Metal acceleration. Cloud spending is zero.

**Research question:** How do quantisation, batching and cache reuse affect LLM serving under limited memory, and which configuration works best for different workloads?

## Submission

- **[Final report](output/pdf/HPC_LLM_Inference_Report.pdf)**: one nine-page report covering the main study, prefill/decode analysis, Amdahl illustration and one/two/four-slot follow-up.
- **[Code and evidence ZIP](output/HPC_LLM_Study_Submission.zip)**: source, tests, report, figures and measured evidence; excludes weights, engine binaries and course materials.
- [Submission manifest](experiments/submission.json): links the two measured runs and report evidence.
- [Main experiment journal](output/stepwise/m1-20261204-124235/EXPERIMENT_JOURNAL.md): hypotheses, changes, measurements and decisions.
- [Slot follow-up journal](output/stepwise/m1-20261204-234907/EXPERIMENT_JOURNAL.md): all slot configurations, negative results and reference drift.

The presentation deck is a separate course deliverable; no PowerPoint file is included here.

## Experiment boundaries

Each comparison follows **baseline -> profile -> hypothesis -> one change -> re-measure -> decision**. A changed workload establishes a new baseline. Results from separate runs are not pooled into a speedup claim.

| Experiment | Configuration path | Fixed client load and workload |
| --- | --- | --- |
| Weight precision | FP16 -> Q8_0 -> Q4_K_M | One client, one slot; 128/1024-token unrelated inputs; reuse off |
| Concurrent serving | One -> four slots | Four clients; selected Q4 weights; same unrelated inputs; reuse off |
| Prefix reuse | Reuse off -> on | Four clients, four slots, Q4; long shared/unrelated inputs |
| Slot follow-up | One -> two -> four slots | Fresh Q4_K_M baseline; four clients; same unrelated inputs; reuse off |

The follow-up reruns both endpoints together with two slots. It retains the same 8192-position total context budget, partitioned into 8192/4096/2048 positions per slot. All measured prompts fit.

Performance inputs are synthetic token arrays; short inputs have 128 tokens and long inputs 1024. Timed responses generate exactly 64 tokens. Each main stage has three repetitions of 12 requests per workload. The cache experiment primes an identical 960-token prefix in every slot for both settings, outside timing, and verifies actual reused-token counts. A separate 40-task natural-language sanity suite permits natural stopping.

Measurements include client TTFT, TPOT, aggregate output tokens/s, request latency, engine prompt/generation intervals, sampled server queues, process RSS and system VM counters. Five-second CPU stack profiles and quality checks are separate from headline performance measurements. Reference rechecks expose some time-dependent drift.

## Understand the code

Start with [the learning guide](docs/LEARNING_GUIDE.md), then [the experiment guide](docs/STEPWISE_GUIDE.md) and [the phase/slot explanation](docs/PHASES_AND_SLOTS.md).

| File or directory | Purpose |
| --- | --- |
| `scripts/setup.py` | Download and verify pinned model and engine dependencies |
| `scripts/stepwise.py` | Declare controls, run stages, profile, audit and select configurations |
| `scripts/study.py` | Shared localhost API, streaming timing, resource monitor and server lifecycle |
| `scripts/stepwise_report.py` | Audit saved runs; generate journals, CSVs, plots and the core report pages |
| `scripts/build_report.py` | Recompute phase evidence and assemble the single final report |
| `scripts/package_submission.py` | Validate and package the report, code and evidence |
| `scripts/demo.py` | Send one natural-language chat request to the local model |
| `scripts/gguf_metadata.py` | Inspect architecture and allocation-related GGUF metadata |
| `experiments/runs/` | Raw requests, declarations, quality checks, profiles and server logs for both studies |
| `output/stepwise/` | Derived journals, signed comparisons, absolute measurements, figures and audits |
| `data/` | Fixed workloads, quality tasks, dependency hashes and model metadata |
| `licenses/` | Upstream model and engine licences |

Raw measurements and run-time source snapshots remain intact. Generated figures are available as PNG and SVG for presentation use.

## Setup and demonstration

The execution runner currently supports Apple Silicon macOS. Use native ARM Python; on this Mac that is `/usr/bin/python3`. Windows execution requires a separate hardware/backend setup and has not been measured.

```sh
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis-lock.txt
/usr/bin/python3 scripts/setup.py
/usr/bin/python3 scripts/demo.py "Explain prefill and decode briefly."
/usr/bin/python3 -B -m unittest discover -s tests -v
```

Setup downloads approximately 6.1 GiB of pinned weights plus the native engine. Dependencies are public; inference uses no external API. The server binds to `127.0.0.1:18765`. Model weights and `vendor/` are excluded from Git and the ZIP.

## Reproduce the measurements and report

Saved measurements are included, so report generation requires no model downloads or inference:

```sh
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/build_report.py
/usr/bin/python3 scripts/package_submission.py
```

To collect fresh measurements, run these sequentially on an otherwise idle Mac, preferably connected to power:

```sh
/usr/bin/python3 scripts/stepwise.py plan
/usr/bin/python3 scripts/stepwise.py smoke
/usr/bin/python3 scripts/stepwise.py run
/usr/bin/python3 scripts/stepwise.py run --experiment batching --precision q4_k_m --slot-sweep
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/build_report.py
/usr/bin/python3 scripts/package_submission.py
```

Every measurement run gets a new timestamped directory. `experiments/latest.json` points to the main study; `experiments/latest-slot-sweep.json` points to the follow-up. The report builder reads those pointers, or explicit `--main-run` and `--slot-run` paths. It never starts inference. Interrupted runs remain marked incomplete and cannot be packaged as completed evidence.

## Interpretation and dependency provenance

The core engine is llama.cpp **b12893**, commit `103b19e9ffff215509c9066a128dfea86cf68069`. Official model weights come from `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`. SHA-256 hashes are pinned in `data/model_manifest.json` and setup code.

The project implements the benchmark harness, controlled experiment flow, measurement collection and analysis. Quantisation, Metal kernels, continuous batching and in-slot prefix reuse use upstream engine implementations; no custom attention kernel or scheduler is claimed.

CPU stack sampling does not establish a GPU roofline or measured bandwidth bottleneck. Process RSS is not total physical GPU memory. Queue gauges are sampled. Ordered stages, synthetic inputs, a shared fanless laptop and the limited quality suite constrain generalisation. The Amdahl chart is hypothetical partial-program acceleration, not a processor-scaling fit or a measured Q4 prediction. A negative or small result remains part of the analysis.
