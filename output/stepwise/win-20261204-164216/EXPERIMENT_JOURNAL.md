# Stepwise experiment journal

Run: `win-20261204-164216`

All signed percentages are AFTER / BEFORE - 1. Throughput increases are favourable; latency increases are degradations. Small changes may reflect run variation.

## Weight precision

One client; unrelated 128- and 1024-token inputs. This is the initial baseline.

### A0_fp16

**Configuration:** `{"cache_prompt": false, "precision": "fp16", "slots": 1}`

**Observation:** Establish this experiment's reference under the declared workload before claiming any gain.

**Hypothesis:** Measure the starting system and profile it before choosing an optimisation.

**One change:** `{}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\01_quantization\A0_fp16`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 6.22 +/- 0.45 | 4580.5 | 89.8 | 0.0 |
| Short unrelated | 11.07 +/- 0.36 | 564.5 | 82.0 | 0.0 |

Quality sanity check: 40/40.

### A1_q8

**Configuration:** `{"cache_prompt": false, "precision": "q8_0", "slots": 1}`

**Observation:** Previous long-input results: 6.22 output tok/s; median TTFT 4580.5 ms; mean engine prompt 4610.9 ms and generation 5703.3 ms; sampled queue maximum 0.0; sampled peak server working set averaged 2437.1 MiB. The prior CPU profile is linked above.

**Hypothesis:** Reducing weight bytes may reduce memory pressure and generation time. Compare with the recorded FP16 profile and paging counters; check quality.

**One change:** `{"precision": {"before": "fp16", "after": "q8_0"}}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\01_quantization\A1_q8`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 8.24 +/- 0.17 | 3939.8 | 59.3 | 0.0 |
| Short unrelated | 16.70 +/- 0.13 | 472.9 | 52.5 | 0.0 |

Quality sanity check: 40/40.

### A2_q4

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 1}`

**Observation:** Previous long-input results: 8.24 output tok/s; median TTFT 3939.8 ms; mean engine prompt 3950.8 ms and generation 3805.1 ms; sampled queue maximum 0.0; sampled peak server working set averaged 2229.9 MiB. The prior CPU profile is linked above.

**Hypothesis:** Further reducing weight bytes may improve throughput beyond Q8. Kernel overhead or quality changes could offset the saving.

**One change:** `{"precision": {"before": "q8_0", "after": "q4_k_m"}}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\01_quantization\A2_q4`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 11.14 +/- 0.02 | 3249.9 | 39.3 | 0.0 |
| Short unrelated | 23.84 +/- 0.72 | 414.7 | 35.0 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| A0_fp16 -> A1_q8 | Long unrelated | +32.5% | -14.0% | -34.0% |
| A0_fp16 -> A1_q8 | Short unrelated | +50.9% | -16.2% | -36.0% |
| A1_q8 -> A2_q4 | Long unrelated | +35.1% | -17.5% | -33.8% |
| A1_q8 -> A2_q4 | Short unrelated | +42.7% | -12.3% | -33.2% |

**Decision:** carry forward `A2_q4`.

Choose the highest declared throughput score among quality-eligible stages. Report all per-workload latency tradeoffs and run variation; this is not a universal optimum.

**Next:** Carry selected weights into a NEW four-client baseline.

## Concurrent serving

Carry forward the selected weights, then establish a NEW baseline at four clients. No speedup is claimed across the load change.

### B0_one_slot

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 1}`

**Observation:** Establish this experiment's reference under the declared workload before claiming any gain.

**Hypothesis:** At four clients, one serving slot may create a queue. Measure deferred requests and first-token latency.

**One change:** `{}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\02_batching\B0_one_slot`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 11.10 +/- 0.06 | 20465.7 | 39.6 | 3.0 |
| Short unrelated | 22.85 +/- 1.15 | 8785.7 | 35.9 | 3.0 |

Quality sanity check: 40/40.

### B1_four_slots

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 4}`

**Observation:** Previous long-input results: 11.10 output tok/s; median TTFT 20465.7 ms; mean engine prompt 3250.2 ms and generation 2514.8 ms; sampled queue maximum 3.0; sampled peak server working set averaged 1414.4 MiB. The prior CPU profile is linked above.

**Hypothesis:** Admitting four active sequences may reduce queueing and increase total throughput, while each user may receive tokens more slowly.

**One change:** `{"slots": {"before": 1, "after": 4}}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\02_batching\B1_four_slots`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 11.82 +/- 0.31 | 6024.4 | 251.2 | 0.0 |
| Short unrelated | 34.27 +/- 2.33 | 1385.9 | 93.2 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| B0_one_slot -> B1_four_slots | Long unrelated | +6.5% | -70.6% | +534.2% |
| B0_one_slot -> B1_four_slots | Short unrelated | +50.0% | -84.2% | +159.5% |

**Decision:** carry forward `B1_four_slots`.

Choose the highest declared throughput score among quality-eligible stages. Report all per-workload latency tradeoffs and run variation; this is not a universal optimum.

**Next:** Carry selected weights and slots into a NEW shared-prefix baseline.

## Prefix reuse

Carry forward selected weights and slots. Establish a NEW baseline including shared prefixes; the unrelated-input control remains.

### C0_reuse_off

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 4}`

**Observation:** Establish this experiment's reference under the declared workload before claiming any gain.

**Hypothesis:** Measure long shared and unrelated inputs with identical slot priming, but no prompt reuse.

**One change:** `{}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\03_cache\C0_reuse_off`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long shared | 11.74 +/- 0.15 | 5885.2 | 245.3 | 0.0 |
| Long unrelated | 11.81 +/- 0.37 | 6039.9 | 241.2 | 0.0 |

Quality sanity check: 40/40.

### C1_reuse_on

**Configuration:** `{"cache_prompt": true, "precision": "q4_k_m", "slots": 4}`

**Observation:** Previous long-input results: 11.74 output tok/s; median TTFT 5885.2 ms; mean engine prompt 4574.2 ms and generation 14830.0 ms; sampled queue maximum 0.0; sampled peak server working set averaged 1499.1 MiB. The prior CPU profile is linked above.

**Hypothesis:** Reusing the shared prefix may reduce prefill and TTFT. The unrelated-input control should have little reusable work; decoding remains necessary.

**One change:** `{"cache_prompt": {"before": false, "after": true}}`

**Profile and raw data:** `experiments\runs\win-20261204-164216\03_cache\C1_reuse_on`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long shared | 27.77 +/- 3.05 | 1093.1 | 125.9 | 0.0 |
| Long unrelated | 11.90 +/- 0.49 | 5227.0 | 253.4 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| C0_reuse_off -> C1_reuse_on | Long shared | +136.5% | -81.4% | -48.7% |
| C0_reuse_off -> C1_reuse_on | Long unrelated | +0.7% | -13.5% | +5.0% |

**Decision:** carry forward `C1_reuse_on`.

Prefer reuse for shared-prefix traffic only if its TTFT decreases without a sanity-suite regression; report the unrelated-input control separately.

**Next:** Conclude the three-experiment study. No further techniques are required to force an improvement.

## Interpretation limits

Profiles are separate diagnostics: Mac CPU stack samples or Windows per-thread CPU time. Neither measures GPU bandwidth. Queue gauges are sampled and can miss brief peaks. RSS is not unique physical GPU memory. Paging counters are system-wide logical page counts. Stages are ordered; baseline rechecks expose some drift but do not eliminate ordering or background-load confounding. Three repetitions and the small quality suite do not establish production SLOs or broad quality equivalence.
