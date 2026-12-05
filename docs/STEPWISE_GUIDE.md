# Read the project as three experiments

The main experiment flow is `scripts/stepwise.py`. It uses the request timing and resource collection in `scripts/study.py`. The final report combines the Mac and Windows main studies with phase analysis and separate serving-slot follow-ups.

## The three boundaries

| Experiment | Starting configuration | Same workload on both sides | One changed setting |
| --- | --- | --- | --- |
| A Weight precision | FP16, one slot, reuse off | One client; short and long unrelated inputs | FP16 to Q8, then Q8 to Q4 |
| B Concurrent serving | Selected weights, one slot, reuse off | Four clients; short and long unrelated inputs | One slot to four slots |
| C Prefix reuse | Selected weights and slots, reuse off | Four clients; long unrelated and long shared inputs | Reuse off to on |

The change from one client in A to four clients in B is a **new workload and a new baseline**. It is not an optimisation gain. Introducing shared-prefix traffic in C is another workload boundary. Only matched before/after measurements inside each experiment support its percentage changes.

All main stages keep total context capacity, KV precision, thread count, batch/microbatch limits, Flash Attention, prompt arrays, output-token count and sampling settings fixed. Model startup and preconditioning are outside the timer.

Four clients are four outstanding API requests. Four slots allow four active sequences in **one model-serving process**; they do not load four model copies or mean four GPUs. The load generator and server run on the machine being measured, communicating over localhost.

The [phase analysis and one/two/four-slot follow-up](PHASES_AND_SLOTS.md) explains the engine timing fields, illustrates Amdahl's partial-program speedup limit and reruns a fresh Q4_K_M/reuse-off slot sweep. It retains separate baselines for the main three-experiment study and the follow-up.

## The order inside one experiment

```text
Write the baseline declaration
    -> benchmark the baseline three times
    -> check quality and capture a separate profile
    -> save the numerical observations

Write the next hypothesis using that evidence
    -> assert that exactly one intended setting changes
    -> benchmark the changed configuration three times
    -> check quality and capture a separate profile
    -> record every gain and degradation

Choose a configuration for the next experiment
    -> repeat the original reference once to expose possible drift
    -> establish the next experiment's own baseline
```

The hypotheses are written before the corresponding measurements. A separate five-second diagnostic is taken at every main stage: CPU stack sampling on Mac, or per-thread CPU-time deltas on Windows. During benchmarks, a lightweight monitor records process residency, system VM counters, and the server's active/deferred-request gauges.

Mac profiles can identify CPU-side waiting on Metal work; Windows counters describe host CPU activity. Neither diagnostic measures GPU bandwidth; it cannot measure GPU occupancy or prove that decode is bandwidth-bound. Queue gauges are sampled, so their maxima can miss brief peaks. Record those limits rather than turning a plausible mechanism into a claimed hardware-counter result.

## How decisions work

The precision and serving-slot experiments select the highest equal-weight geometric mean of the two throughput ratios, among stages that do not lose points on the fixed quality sanity suite. This objective is declared before measurement. All individual latency, throughput and quality results remain visible, even if they conflict with the chosen throughput objective.

The prefix experiment uses shared-input TTFT as its primary objective, with the same quality gate. Unrelated-input behavior is a control. A selected cache configuration applies to repeated-prefix traffic; it is not a claim that all requests benefit.

These rules select a working configuration by observed means. They do not establish statistical significance, a production SLO, or general quality equivalence. A baseline can remain selected if every candidate is worse. The project ends after these three bounded questions; it does not continue testing techniques until a positive result appears.

## Start with these commands

From the project directory on the current Apple Silicon Mac:

```sh
# Print the boundaries without starting a model.
/usr/bin/python3 scripts/stepwise.py plan

# Short runtime check. Writes only under tmp/stepwise-smoke/.
/usr/bin/python3 scripts/stepwise.py smoke

# Fresh, complete three-experiment run. It does not overwrite the old study.
/usr/bin/python3 scripts/stepwise.py run

# Produce the journal, CSV comparisons and plots for the latest completed main run.
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/stepwise_report.py

# Build the single final PDF from the completed main and slot-follow-up runs.
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/build_report.py
```

To study just one block:

```sh
/usr/bin/python3 scripts/stepwise.py run --experiment quantization
/usr/bin/python3 scripts/stepwise.py run --experiment batching --precision q4_k_m
/usr/bin/python3 scripts/stepwise.py run --experiment cache --precision q4_k_m --slots 4
```

Standalone blocks use the supplied starting configuration. They do not claim that a prior experiment selected it. A full run carries its measured selection into the next block automatically.

Each run gets a timestamped directory under `experiments/runs/`. The `run.json` status distinguishes a complete run from partial evidence after a failure. Failed runs are kept; they are not silently reused as successful measurements. Re-running creates a new directory. The active runner supports Windows Intel Vulkan execution; see [Windows setup](WINDOWS.md). Windows and Mac use separate main/follow-up pointers. The original recorded source snapshots remain alongside their raw measurements.

## Connect the files to the reasoning

```text
experiments/runs/<run-id>/
  protocol.json                    Fixed controls and data hashes
  hardware.json                    Machine and engine details
  provenance/                      Snapshot of the code and workload used
  01_quantization/
    experiment.json                Boundary and declared objective
    A0_fp16/
      hypothesis.json              Declaration before timing starts
      results/                     Each timed repetition
      quality.json                 Natural-language answers and exact matches
      profile/                     Separate stack sample and diagnostic requests
      logs/                        Native engine log and allocations
      stage_summary.json           Measurements and observations
    A1_q8/                         Only precision changes
    A2_q4/                         Only precision changes again
    decision.json                  What was selected and why
    reference_recheck/              Original reference measured once more
  02_batching/                     Its own baseline and one-factor comparison
  03_cache/                        Its own baseline and one-factor comparison

output/stepwise/<run-id>/
  EXPERIMENT_JOURNAL.md             Read this first for the engineering story
  comparisons.csv                  Signed adjacent and initial-baseline deltas
  stages.csv                       Absolute measurements for every stage
  figures/                         One comparison plot per experiment
  audit.json                       Request and control validation

output/pdf/HPC_LLM_Inference_Report.pdf
                                   Single final report covering all four measured runs
```

Positive percentages always mean the number increased. That is favourable for throughput, but a degradation for latency. Both the adjacent change and the change from the experiment's initial baseline appear in `comparisons.csv`. No percentage is computed across different experiment boundaries.

## Code reading order

1. `stepwise.experiment()` shows the baseline, candidate, one-change assertion and decision.
2. `stepwise.run_stage()` performs one stage: declare, measure, quality-check, profile and summarise.
3. `stepwise.condition_slots()` explains identical warmup and prefix priming.
4. `study.run_cell()` handles a batch of measured requests.
5. `study.stream_request()` records the arriving token IDs and timestamps.
6. `stepwise_report.transitions()` computes the before/after percentages.

Read one stage directory beside the code that generated it. That connects the hypothesis, actual configuration, raw numbers, profile and conclusion without reading the entire repository at once.
