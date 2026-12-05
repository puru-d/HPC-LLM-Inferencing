# Stepwise experiment journal

Run: `win-slots-20261205-004732`

All signed percentages are AFTER / BEFORE - 1. Throughput increases are favourable; latency increases are degradations. Small changes may reflect run variation.

## Concurrent serving

Carry forward the selected weights, then establish a NEW baseline at four clients. No speedup is claimed across the load change.

### S0_one_slot

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 1}`

**Observation:** Establish this experiment's reference under the declared workload before claiming any gain.

**Hypothesis:** At four clients and one active slot, queueing may dominate TTFT; establish a fresh reference.

**One change:** `{}`

**Profile and raw data:** `experiments\runs\win-slots-20261205-004732\02_batching\S0_one_slot`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 9.63 +/- 0.30 | 23156.7 | 47.6 | 3.0 |
| Short unrelated | 18.87 +/- 0.10 | 10403.4 | 44.5 | 3.0 |

Quality sanity check: 40/40.

### S1_two_slots

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 2}`

**Observation:** Previous long-input results: 9.63 output tok/s; median TTFT 23156.7 ms; mean engine prompt 3622.7 ms and generation 3023.3 ms; sampled queue maximum 3.0; sampled peak server working set averaged 1412.4 MiB. The prior CPU profile is linked above.

**Hypothesis:** Two active slots may reduce queueing and increase total throughput, while increasing per-user TPOT. Test for an intermediate tradeoff.

**One change:** `{"slots": {"before": 1, "after": 2}}`

**Profile and raw data:** `experiments\runs\win-slots-20261205-004732\02_batching\S1_two_slots`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 11.12 +/- 0.18 | 15139.2 | 122.1 | 2.0 |
| Short unrelated | 26.98 +/- 1.81 | 5277.4 | 64.1 | 2.0 |

Quality sanity check: 40/40.

### S2_four_slots

**Configuration:** `{"cache_prompt": false, "precision": "q4_k_m", "slots": 4}`

**Observation:** Previous long-input results: 11.12 output tok/s; median TTFT 15139.2 ms; mean engine prompt 3756.5 ms and generation 7450.0 ms; sampled queue maximum 2.0; sampled peak server working set averaged 1491.3 MiB. The prior CPU profile is linked above.

**Hypothesis:** Four active slots may further reduce queueing, but additional concurrent work may worsen TPOT or cease improving throughput. Retain any regression.

**One change:** `{"slots": {"before": 2, "after": 4}}`

**Profile and raw data:** `experiments\runs\win-slots-20261205-004732\02_batching\S2_four_slots`

| Workload | Output tok/s (mean +/- SD) | TTFT ms | TPOT ms | Sampled max queue |
| --- | ---: | ---: | ---: | ---: |
| Long unrelated | 10.50 +/- 0.28 | 6865.8 | 278.5 | 0.0 |
| Short unrelated | 30.64 +/- 1.33 | 1705.0 | 102.9 | 0.0 |

Quality sanity check: 40/40.

### Stage-to-stage changes

| Transition | Workload | Throughput change | TTFT change | TPOT change |
| --- | --- | ---: | ---: | ---: |
| S0_one_slot -> S1_two_slots | Long unrelated | +15.4% | -34.6% | +156.7% |
| S0_one_slot -> S1_two_slots | Short unrelated | +43.0% | -49.3% | +44.2% |
| S1_two_slots -> S2_four_slots | Long unrelated | -5.6% | -54.6% | +128.1% |
| S1_two_slots -> S2_four_slots | Short unrelated | +13.6% | -67.7% | +60.4% |

**Decision:** carry forward `S2_four_slots`.

Equal-weight geometric mean of output-throughput ratios with no loss on the fixed sanity suite.

**Next:** Report throughput, waiting and streaming tradeoffs.

## Interpretation limits

Profiles are separate diagnostics: Mac CPU stack samples or Windows per-thread CPU time. Neither measures GPU bandwidth. Queue gauges are sampled and can miss brief peaks. RSS is not unique physical GPU memory. Paging counters are system-wide logical page counts. Stages are ordered; baseline rechecks expose some drift but do not eliminate ordering or background-load confounding. Three repetitions and the small quality suite do not establish production SLOs or broad quality equivalence.
