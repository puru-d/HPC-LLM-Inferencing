# Stepwise experiment journal

Run: `m1-20261204-124235`

All signed percentages are AFTER / BEFORE - 1. Throughput increases are favourable; latency increases are degradations. Small changes may reflect run variation.

## Weight precision

One client; unrelated 128- and 1024-token inputs. This is the initial baseline.

### A0_fp16

**Configuration:** `{"cache_prompt": false, "precision": "fp16", "slots": 1}`

**Observation:** Establish this experiment's reference under the declared workload before claiming any gain.

**Hypothesis:** Measure the starting system and profile it before choosing an optimisation.

**One change:** `{}`

**Profile and raw data:** `experiments/runs/m1-20261204-124235/01_quantization/A0_fp16`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 12.87 +/- 0.08 | 1580.7 | 53.6 | 0.0 |
| Short unrelated | 17.97 +/- 0.17 | 201.8 | 53.2 | 0.0 |

Quality sanity check: 40/40.

### A1_q8

**Configuration:** `{"cache_prompt": false, "precision": "q8_0", "slots": 1}`

**Observation:** Previous long-input results: 12.87 output tok/s; median TTFT 1580.7 ms; mean engine prompt 1579.9 ms and generation 3389.4 ms; sampled queue maximum 0.0; mean logical swap-in volume 127.13541666666667 MiB/run. The prior CPU profile is linked above; these observations motivate a test, not a claim of measured GPU bandwidth.

**Hypothesis:** Reducing weight bytes may reduce memory pressure and generation time. Compare with the recorded FP16 profile and paging counters; check quality.

**One change:** `{"precision": {"before": "fp16", "after": "q8_0"}}`

**Profile and raw data:** `experiments/runs/m1-20261204-124235/01_quantization/A1_q8`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 15.98 +/- 0.11 | 2002.5 | 31.6 | 0.0 |
| Short unrelated | 27.32 +/- 2.51 | 238.9 | 32.6 | 0.0 |

Quality sanity check: 40/40.

### A2_q4

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 1}`

**Observation:** Previous long-input results: 15.98 output tok/s; median TTFT 2002.5 ms; mean engine prompt 2007.1 ms and generation 1994.7 ms; sampled queue maximum 0.0; mean logical swap-in volume 11.401041666666666 MiB/run. The prior CPU profile is linked above; these observations motivate a test, not a claim of measured GPU bandwidth.

**Hypothesis:** Further reducing weight bytes may improve throughput beyond Q8. Kernel overhead or quality changes could offset the saving.

**One change:** `{"precision": {"before": "q8_0", "after": "q4_k_m"}}`

**Profile and raw data:** `experiments/runs/m1-20261204-124235/01_quantization/A2_q4`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 17.20 +/- 0.08 | 2233.7 | 23.5 | 0.0 |
| Short unrelated | 36.94 +/- 0.14 | 269.6 | 23.2 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| A0_fp16 -> A1_q8 | Long unrelated | +24.2% | +26.7% | -41.0% |
| A0_fp16 -> A1_q8 | Short unrelated | +52.0% | +18.3% | -38.8% |
| A1_q8 -> A2_q4 | Long unrelated | +7.6% | +11.5% | -25.6% |
| A1_q8 -> A2_q4 | Short unrelated | +35.2% | +12.9% | -28.7% |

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

**Profile and raw data:** `experiments/runs/m1-20261204-124235/02_batching/B0_one_slot`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 16.78 +/- 0.33 | 13699.9 | 24.2 | 3.0 |
| Short unrelated | 35.77 +/- 1.34 | 5656.9 | 24.1 | 3.0 |

Quality sanity check: 40/40.

### B1_four_slots

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 4}`

**Observation:** Previous long-input results: 16.78 output tok/s; median TTFT 13699.9 ms; mean engine prompt 2286.1 ms and generation 1528.3 ms; sampled queue maximum 3.0; mean logical swap-in volume 26.083333333333332 MiB/run. The prior CPU profile is linked above; these observations motivate a test, not a claim of measured GPU bandwidth.

**Hypothesis:** Admitting four active sequences may reduce queueing and increase total throughput, while each user may receive tokens more slowly.

**One change:** `{"slots": {"before": 1, "after": 4}}`

**Profile and raw data:** `experiments/runs/m1-20261204-124235/02_batching/B1_four_slots`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 19.45 +/- 0.90 | 4113.8 | 143.2 | 0.0 |
| Short unrelated | 62.12 +/- 2.80 | 1061.7 | 48.6 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| B0_one_slot -> B1_four_slots | Long unrelated | +15.9% | -70.0% | +491.0% |
| B0_one_slot -> B1_four_slots | Short unrelated | +73.7% | -81.2% | +102.1% |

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

**Profile and raw data:** `experiments/runs/m1-20261204-124235/03_cache/C0_reuse_off`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long shared | 19.39 +/- 0.08 | 4141.8 | 145.3 | 0.0 |
| Long unrelated | 19.35 +/- 0.16 | 4111.2 | 145.8 | 0.0 |

Quality sanity check: 40/40.

### C1_reuse_on

**Configuration:** `{"cache_prompt": true, "precision": "q4_k_m", "slots": 4}`

**Observation:** Previous long-input results: 19.39 output tok/s; median TTFT 4141.8 ms; mean engine prompt 3279.5 ms and generation 8183.1 ms; sampled queue maximum 0.0; mean logical swap-in volume 2.1302083333333335 MiB/run. The prior CPU profile is linked above; these observations motivate a test, not a claim of measured GPU bandwidth.

**Hypothesis:** Reusing the shared prefix may reduce prefill and TTFT. The unrelated-input control should have little reusable work; decoding remains necessary.

**One change:** `{"cache_prompt": {"before": false, "after": true}}`

**Profile and raw data:** `experiments/runs/m1-20261204-124235/03_cache/C1_reuse_on`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long shared | 66.09 +/- 0.78 | 683.4 | 50.9 | 0.0 |
| Long unrelated | 18.64 +/- 0.24 | 4123.4 | 151.6 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| C0_reuse_off -> C1_reuse_on | Long shared | +240.9% | -83.5% | -65.0% |
| C0_reuse_off -> C1_reuse_on | Long unrelated | -3.7% | +0.3% | +3.9% |

**Decision:** carry forward `C1_reuse_on`.

Prefer reuse for shared-prefix traffic only if its TTFT decreases without a sanity-suite regression; report the unrelated-input control separately.

**Next:** Conclude the three-experiment study. No further techniques are required to force an improvement.

## Interpretation limits

Profiles are separate diagnostics: Mac CPU stack samples or Windows per-thread CPU time. Neither measures GPU bandwidth. Queue gauges are sampled and can miss brief peaks. RSS is not unique physical GPU memory. Paging counters are system-wide logical page counts. Stages are ordered; baseline rechecks expose some drift but do not eliminate ordering or background-load confounding. Three repetitions and the small quality suite do not establish production SLOs or broad quality equivalence.
