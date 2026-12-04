# Stepwise experiment journal

Run: `m1-20261204-234907`

All signed percentages are AFTER / BEFORE - 1. Throughput increases are favourable; latency increases are degradations. Small changes may reflect run variation.

## Concurrent serving

Carry forward the selected weights, then establish a NEW baseline at four clients. No speedup is claimed across the load change.

### S0_one_slot

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 1}`

**Observation:** Establish this experiment's reference under the declared workload before claiming any gain.

**Hypothesis:** At four clients and one active slot, queueing may dominate TTFT; establish a fresh reference.

**One change:** `{}`

**Profile and raw data:** `experiments/runs/m1-20261204-234907/02_batching/S0_one_slot`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 19.39 +/- 0.08 | 11780.1 | 22.0 | 3.0 |
| Short unrelated | 39.81 +/- 0.64 | 5029.3 | 21.6 | 3.0 |

Quality sanity check: 40/40.

### S1_two_slots

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 2}`

**Observation:** Previous long-input results: 19.39 output tok/s; median TTFT 11780.1 ms; mean engine prompt 1910.6 ms and generation 1388.4 ms; sampled queue maximum 3.0; mean logical swap-in volume 4.776041666666667 MiB/run. The prior CPU profile is linked above; these observations motivate a test, not a claim of measured GPU bandwidth.

**Hypothesis:** Two active slots may reduce queueing and increase total throughput, while increasing per-user TPOT. Test for an intermediate tradeoff.

**One change:** `{"slots": {"before": 1, "after": 2}}`

**Profile and raw data:** `experiments/runs/m1-20261204-234907/02_batching/S1_two_slots`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 18.21 +/- 0.08 | 9317.2 | 75.1 | 2.0 |
| Short unrelated | 41.15 +/- 0.74 | 3404.1 | 44.5 | 2.0 |

Quality sanity check: 40/40.

### S2_four_slots

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 4}`

**Observation:** Previous long-input results: 18.21 output tok/s; median TTFT 9317.2 ms; mean engine prompt 2285.1 ms and generation 4554.0 ms; sampled queue maximum 2.0; mean logical swap-in volume 0.3333333333333333 MiB/run. The prior CPU profile is linked above; these observations motivate a test, not a claim of measured GPU bandwidth.

**Hypothesis:** Four active slots may further reduce queueing, but additional concurrent work may worsen TPOT or cease improving throughput. Retain any regression.

**One change:** `{"slots": {"before": 2, "after": 4}}`

**Profile and raw data:** `experiments/runs/m1-20261204-234907/02_batching/S2_four_slots`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 21.61 +/- 0.04 | 3633.9 | 130.7 | 0.0 |
| Short unrelated | 69.53 +/- 0.57 | 946.2 | 43.4 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| S0_one_slot -> S1_two_slots | Long unrelated | -6.1% | -20.9% | +241.2% |
| S0_one_slot -> S1_two_slots | Short unrelated | +3.4% | -32.3% | +105.7% |
| S1_two_slots -> S2_four_slots | Long unrelated | +18.6% | -61.0% | +74.0% |
| S1_two_slots -> S2_four_slots | Short unrelated | +69.0% | -72.2% | -2.5% |

**Decision:** carry forward `S2_four_slots`.

Choose the highest declared throughput score among quality-eligible stages. Report all per-workload latency tradeoffs and run variation; this is not a universal optimum.

**Next:** Conclude the predeclared one/two/four-slot extension. Report throughput, waiting and streaming tradeoffs without claiming a universal optimum.

## Interpretation limits

Profiles are separate CPU stack samples and do not measure GPU bandwidth. Queue gauges are sampled and can miss brief peaks. RSS is not unique physical GPU memory. Paging counters are system-wide logical page counts. Stages are ordered; baseline rechecks expose some drift but do not eliminate ordering or background-load confounding. Three repetitions and the small quality suite do not establish production SLOs or broad quality equivalence.

## Reference recheck: do not hide drift

| Workload | Initial one-slot tok/s | Later one-slot tok/s | Change |
| --- | ---: | ---: | ---: |
| Long unrelated | 19.39 | 16.98 | -12.4% |
| Short unrelated | 39.81 | 36.68 | -7.9% |

The reference recheck is separate from the original three-repetition baseline. Small between-stage differences cannot confidently be assigned to slot count alone. See `phase_evidence.json` and `phase_requests.csv` for the exact source of the independent one-client prefill/decode chart. The Amdahl example is hypothetical.
