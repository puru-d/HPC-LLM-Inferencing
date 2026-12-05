# High-Performance LLM Inference and Serving

HPC Capstone Project 2. A controlled study of quantisation, concurrent serving and prefix reuse using Qwen2.5-1.5B-Instruct and llama.cpp on two laptops:

| Recorded setup | Apple M1 MacBook Air | Windows Intel laptop |
| --- | --- | --- |
| Host memory | 8 GiB unified memory | About 15.7 GiB recorded system RAM |
| GPU/backend | Apple M1, Metal | Intel Iris Xe, Vulkan |
| Execution split | 29/29 layers offloaded | 14/29 layers offloaded; remaining layers on Core i7-1355U CPU |

**Research question:** Which optimisations improve which parts of LLM serving, and do their tradeoffs transfer across these two hardware/backend configurations?

## Submission entry point

- **[Consolidated report](output/pdf/HPC_LLM_Inference_Report.pdf)**: one eleven-page report covering both platforms, three techniques, the slot follow-up, phase analysis, Amdahl illustration, diagnostics and limitations.
- [Submission manifest](experiments/submission.json): the four run directories, hashes, report and derived evidence.
- [Consolidated audit](output/analysis/audit.json): 1,440 primary requests, 192 separate reference rechecks and 120 diagnostic requests excluded from headline results.
- [Cross-platform measurements](output/analysis/cross_platform.csv), [reference rechecks](output/analysis/reference_checks.csv), [phase means](output/analysis/phases.csv) and [144 per-request phase sources](output/analysis/phase_requests.csv).
- [Combined PNG/SVG figures](output/figures) for presentation use.

**Presentation:** [PowerPoint deck](output/presentation/HPC_LLM_Capstone_Presentation.pptx) and [speaker notes](output/presentation/SPEAKER_NOTES.md), with Puru Dewan and GV Nikhil. Twelve main slides target about seven minutes, followed by five backup slides. The original charts support the rehearsed speech.

**Reference reports:** [Mac](output/pdf/Mac_M1_Report.pdf), [Windows](output/pdf/Windows_Intel_Report.pdf), and [Windows–Mac comparison](output/pdf/Windows_Mac_Comparison_Report.pdf). These three PDFs are restored unchanged. The [report index](output/pdf/README.md) explains which report to use.

For code submission, use this repository's `main` branch or GitHub **Code -> Download ZIP**. A generated ZIP is not stored inside the repository. Weights, engine binaries, local archives and course materials are excluded. Presentation structure and rebuild information are in [the rehearsal guide](output/presentation/README.md).

## Experiments and saved evidence

The reasoning loop is **baseline -> profile/diagnostic -> hypothesis -> one change -> re-measure -> decision**. A changed workload establishes a new baseline. Negative results and reference drift remain in the record.

| Experiment | Configuration path | Fixed workload boundary |
| --- | --- | --- |
| Weight precision | FP16 -> Q8_0 -> Q4_K_M | One client, one slot, reuse off; short/long unrelated inputs |
| Concurrent serving | One -> four active slots | Four clients, Q4_K_M, reuse off; same unrelated inputs |
| Prefix reuse | Reuse off -> on | Four clients, four slots, Q4_K_M; long shared/unrelated inputs |
| Fresh slot follow-up | One -> two -> four slots | Four clients, Q4_K_M, reuse off; endpoints rerun together with two slots |

| Study | Mac journal | Windows journal |
| --- | --- | --- |
| Main three experiments | [m1-20261204-124235](output/stepwise/m1-20261204-124235/EXPERIMENT_JOURNAL.md) | [win-20261204-164216](output/stepwise/win-20261204-164216/EXPERIMENT_JOURNAL.md) |
| Slot follow-up | [m1-20261204-234907](output/stepwise/m1-20261204-234907/EXPERIMENT_JOURNAL.md) | [win-slots-20261205-004732](output/stepwise/win-slots-20261205-004732/EXPERIMENT_JOURNAL.md) |

Each run retains raw request streams, hypotheses written before measurements, quality answers, diagnostics, server logs, hardware metadata and the exact source snapshot used. Consolidation recalculates existing evidence; it does not replace the original Windows or Mac measurements with a new benchmark.

## Understand the code

Start with [the learning guide](docs/LEARNING_GUIDE.md), [experiment guide](docs/STEPWISE_GUIDE.md), [phase/slot explanation](docs/PHASES_AND_SLOTS.md) and [Windows setup notes](docs/WINDOWS.md).

| Source | Purpose |
| --- | --- |
| `scripts/setup.py` | Select, download and SHA-256-verify the pinned native runtime and model files |
| `scripts/stepwise.py` | Shared experiment flow, one-change assertions, quality checks, platform diagnostics and decisions |
| `scripts/study.py` | Platform-specific server lifecycle and resource collection; shared API and streaming timing |
| `scripts/evidence.py` | Audit controls, data hashes, raw metrics, scores and stage summaries without inference |
| `scripts/stepwise_report.py` | Per-run journals, CSV comparisons and figures |
| `scripts/build_report.py` | Reproducible cross-platform tables, phase sources, figures, audit, manifest and final PDF |
| `scripts/demo.py` | One local natural-language chat request |
| `scripts/gguf_metadata.py` | Architecture and allocation-related GGUF metadata |

## Rebuild the report without inference

All saved measurements are included. No weights, GPU, cloud account or external model API are needed to rebuild the report.

Apple Silicon macOS:

```sh
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis-lock.txt
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/build_report.py
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python.exe scripts\build_report.py
```

The analysis lock file records the Mac Python 3.9 environment. The direct analysis requirements permit dependency resolution for Windows Python 3.13. The original Windows Python version was 3.13.5; the original driver and psutil versions were not recorded. Future Windows setup pins psutil explicitly and records its version.

## Install and run inference

The native targets are Apple Silicon macOS and Windows x64 with Intel Vulkan graphics. Setup verifies official release digests from `data/engine_release.json`. The Windows adapter preserves the measured 14-layer offload split; it does not claim this is optimal.

Mac:

```sh
/usr/bin/python3 scripts/setup.py --plan
/usr/bin/python3 scripts/setup.py
/usr/bin/python3 scripts/demo.py "Explain prefill and decode briefly."
/usr/bin/python3 scripts/stepwise.py smoke
/usr/bin/python3 scripts/stepwise.py run
/usr/bin/python3 scripts/stepwise.py run --experiment batching --precision q4_k_m --slot-sweep
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe scripts\setup.py --plan
.\.venv\Scripts\python.exe scripts\setup.py
.\.venv\Scripts\python.exe scripts\demo.py "Explain prefill and decode briefly."
.\.venv\Scripts\python.exe scripts\stepwise.py smoke
.\.venv\Scripts\python.exe scripts\stepwise.py run
.\.venv\Scripts\python.exe scripts\stepwise.py run --experiment batching --precision q4_k_m --slot-sweep
```

Inference uses `127.0.0.1:18765` and no paid services. Setup requires approximately 6.1 GiB of model downloads plus the runtime. Run experiments sequentially on an otherwise idle machine, preferably connected to power. The server refuses to take over an occupied port and stops its own child process on exit.

Each fresh run gets a new directory. Mac pointers are `experiments/latest.json` and `latest-slot-sweep.json`; Windows pointers are `latest-windows.json` and `latest-windows-slot-sweep.json`. A fresh Windows run does not overwrite Mac pointers. Report generation reads all four pointers and rejects incomplete or mismatched evidence.

## Tests and interpretation limits

```sh
/usr/bin/python3 -B -m unittest discover -s tests -v
```

On Windows use `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`. Tests cover streaming token IDs, metric accounting, one-change controls, cache priming, quality gates, cross-platform paths, dataset line endings, raw-evidence validation and native archive installation logic.

The final study uses synthetic 128/1024-token inputs and exactly 64 output tokens, with three repeats of twelve requests per workload. Total context stays 8192 positions: one/two/four slots get 8192/4096/2048 each. Client workers are closed-loop; no production arrival-rate or tail-latency SLO is established. Forty easy quality tasks are a sanity check, not broad answer-quality equivalence.

Mac stack samples and Windows thread CPU-time deltas measure different quantities. RSS is not total physical GPU memory; VM counters are system-wide. Ordered stages and a shared laptop permit drift. No measured roofline, isolated OS speedup, optimal offload split, or general Mac-versus-Windows conclusion is claimed. Amdahl curves are hypothetical phase-sum illustrations with prompt processing held fixed.

The engine is llama.cpp **b12893**, commit `103b19e9ffff215509c9066a128dfea86cf68069`. Model files come from `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, with pinned weight hashes. The project implements the controlled evaluation and analysis; kernels, quantisation, scheduling and prefix reuse use upstream implementations. Upstream licences are retained in `licenses/`.
