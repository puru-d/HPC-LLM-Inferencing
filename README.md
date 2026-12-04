# High Performance LLM Inference and Serving

HPC Capstone Project 2. A controlled serving study of quantisation, continuous batching and prefix reuse on an Apple M1 MacBook Air with 8 GB unified memory. No paid services or external model APIs are used.

The research question is: **How do quantisation, batching and cache reuse affect LLM serving under limited memory, and which configuration works best for different workloads?**

## Start here for the stepwise study

The current experiment flow follows **baseline -> profile -> hypothesis -> one change -> re-measure -> decision**. It separates weight precision, concurrent serving and prefix reuse into three bounded experiments. Each has its own baseline and matched workloads, with gains and degradations retained. The original broad study and its report remain available below.

Read [the stepwise guide](docs/STEPWISE_GUIDE.md) for the boundaries, code flow and commands. Fresh runs are stored under `experiments/runs/`; their journals, comparison CSVs, plots and reports are generated under `output/stepwise/`. `experiments/latest.json` points to the latest completed run. The runner currently targets Apple Silicon macOS; Windows execution will be set up separately.

```sh
/usr/bin/python3 scripts/stepwise.py plan
/usr/bin/python3 scripts/stepwise.py run
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/stepwise_report.py
```

Latest complete M1 run (4 December 2026):

- [Experiment journal with hypotheses and decisions](output/stepwise/m1-20261204-124235/EXPERIMENT_JOURNAL.md)
- [Stepwise report PDF](output/stepwise/m1-20261204-124235/HPC_LLM_Stepwise_Report.pdf)
- [Signed before/after comparisons](output/stepwise/m1-20261204-124235/comparisons.csv)
- [Absolute stage measurements](output/stepwise/m1-20261204-124235/stages.csv)
- [Raw stage results and profiles](experiments/runs/m1-20261204-124235)

## Original broad study deliverables

- `output/HPC_LLM_Inference_Report.pdf`: methods, results, interpretation and limitations.
- `output/figures/`: PNG and SVG figures suitable for presentation or a report.
- `output/summary.csv`: per-configuration aggregate statistics.
- `output/runs.csv` and `output/requests.csv`: machine-readable measurements.
- `output/audit.json`: measurement consistency checks.
- `results/`: raw request streams, final server timings, quality responses and resource samples.
- `logs/`: server logs and a separate CPU sampling profile.
- `data/`: exact workloads, quality tasks, hardware, model metadata and hashes.
- `docs/LEARNING_GUIDE.md`: explanations and viva preparation.

## Experimental controls

The inference engine is the official native ARM llama.cpp binary release **b12893**, commit `103b19e9ffff215509c9066a128dfea86cf68069`. The model repository is `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`. Publisher-provided FP16, Q8_0 and Q4_K_M weights share the tokenizer and model architecture. Hashes are pinned in `data/model_manifest.json`.

Performance prompts are exact token arrays: short inputs have 128 tokens; long inputs have 1024. All performance responses generate 64 tokens, with EOS ignored. This controls output length; it is not a recommended production policy. Quality checks instead use natural language, the model's chat template and natural stopping.

The client uses the native `/completion` streaming endpoint to retain token IDs and engine timings. The same server also exposes `/v1/chat/completions`, which is used for quality checks. The benchmark is closed-loop: C client workers keep at most C requests outstanding. It does not claim a fixed arrival rate or open-loop production capacity.

Main server settings are 4 CPU threads, 512 logical batch size, 128 physical microbatch size, GPU offload requested for all layers, Flash Attention enabled, and 8192 total KV token positions. The slot count changes from 1 to 4 for batching comparisons; the total context-token budget remains fixed. With 4 slots, each has 2048 positions. Explicit `--cache-ram 0` disables the separate RAM prompt-cache tier; `cache_prompt` controls reuse within retained slots.

Every core cell uses 12 requests and three repetitions. Cache and combined cells exclude the exact priming request and use 11 requests per repetition. Configurations/cells are shuffled with recorded seeds. There is no concurrent benchmark process during the study. Instrumented profiling runs are separate and excluded from headline timing results.

## Reproduce on Apple Silicon

Use native ARM Python. On this Mac `/usr/bin/python3` is ARM, while `/usr/local/bin/python3` and CMake run under Intel emulation. The prebuilt engine avoids that compiler mismatch.

```sh
# About 6.1 GiB for model files, plus engine, results and Python dependencies.
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis-lock.txt

# Downloads only public, pinned model/engine artifacts; verifies SHA-256.
/usr/bin/python3 scripts/setup.py

# Check metric accounting using a local fake streaming server.
/usr/bin/python3 -B -m unittest discover -s tests -v

# Smoke test and save deterministic workloads.
/usr/bin/python3 scripts/study.py pilot

# Run sequentially. These commands are offline after setup.
/usr/bin/python3 scripts/study.py study
/usr/bin/python3 scripts/study.py quality
/usr/bin/python3 scripts/study.py extras

# Generate figures, CSVs, audit and PDF from the completed raw runs.
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/analyze.py

# After reviewing the report and figures, package the reproducible study.
/usr/bin/python3 scripts/package_submission.py
```

`scripts/run_all.sh` runs the same sequence after the analysis virtual environment is installed. The server binds only to `127.0.0.1:18765`. No cloud account or paid endpoint is required. Python uses its standard library for the benchmark; third-party packages are only used to generate analysis artifacts.

Keep the machine on power and avoid heavy background tasks. Preserve a record of background conditions. A fanless shared laptop cannot reproduce datacenter isolation; use the saved VM counters and variation across repetitions to judge uncertainty.

## Resume and rerun

Completed main-study cells are skipped on rerun. Each JSON file is written only after a cell completes. Do not change benchmark settings and mix old results in the same directory. For a fresh study, rename `results/` and `logs/` to archive them, create new empty directories, and regenerate the pilot workloads. Never pick only the fastest repetition for reporting.

If interrupted, the Python server context manager terminates its own child. For a hard crash, inspect the process holding port 18765 and its command before stopping it. The script refuses to take over an occupied port and does not kill other servers.

To use the model interactively after the study:

```sh
# One request; starts and stops its own local server.
/usr/bin/python3 scripts/demo.py "Explain why batching can improve LLM throughput."

# Or keep a server running for the browser UI and API:
vendor/llama-b12893/llama-server \
  -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 18765 -ngl 99 -c 8192 -np 4 \
  -t 4 -b 512 -ub 128 --cache-ram 0
```

Then open `http://127.0.0.1:18765` in a browser. This is an optional interactive mode, separate from the controlled experiment.

## How to read the results

- **TTFT** includes server queueing and prefill, measured at the client.
- **TPOT** is `(last token arrival - first token arrival) / (output tokens - 1)`.
- **Throughput** is total generated output tokens divided by the entire timed workload duration, including prefill and queueing.
- **Error bars** are sample SD across three repetitions, not confidence intervals.
- **p95** in the CSV is pooled across 33 or 36 requests; treat it as exploratory.
- **Reuse** is `final.timings.cache_n`. The top-level `tokens_cached` field describes retained tokens after a request and must not be treated as reused prompt tokens.
- **RSS** is process residency. It is not unique physical GPU allocation and must not be added to Metal allocation counters as if disjoint.
- **Swap** allocation may predate a run. Use before/after `vm_stat` and swap counters to investigate active paging.

Core results compare GPU inference against GPU inference. The one-slot baseline makes serial queueing explicit. The four-slot/single-client cells check whether the server configuration itself affects a single user's experience. Concurrent clients on one GPU do not constitute multi-device strong or weak scaling.

## Quality evaluation

Forty fixed tasks cover 24 arithmetic questions, 8 capital-city facts and 8 structured-field extractions. The same chat prompt, greedy decoding, seed and 32-token limit apply to all weight precisions. Matching is case-insensitive exact match after trimming outer whitespace. Punctuation or explanation can cause an exact-match failure. This is an intentionally small sanity check, not a general capability benchmark.

The suite covers weight precision with FP16 KV and one client. The exploratory Q8 KV extension is not covered by that quality comparison; retain FP16 KV for the default serving configuration until a separate quality check justifies changing it.

## Source and attribution

llama.cpp and Qwen model weights are upstream dependencies. The original project contribution is the benchmark harness, workload design, controls, resource collection, repeated experiment matrix and analysis. No custom attention kernel or scheduler is claimed. Codex assisted implementation. Review the code and interpret the measurements before presenting.

The course documents and lectures remain in their original locations and are not included in a public submission archive. Do not publish licensed lecture material with the codebase. The model and runtime licenses are retained alongside downloaded artifacts; model weights and binaries are excluded from the submission ZIP and downloaded by the setup script.
