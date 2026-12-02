# Experiment decisions and evidence

The final report uses three repetitions, not the preliminary numbers observed while the study was running. Exact per-run observations remain in `results/`, with summaries in `output/`.

## Working baseline

The native ARM release was selected after a source-build attempt encountered an Intel CMake / ARM compiler-library mismatch. This is a tooling decision, not a claimed inference optimisation. Engine and model artifacts were pinned and verified before measurement.

A small pilot verified native execution, successful streaming, fixed generation lengths and agreement between streamed token IDs and the server's generated-token count. A fake streaming server test independently checked multi-token network chunks and rejected inconsistent token counts.

The standard GPU execution path is retained throughout. FP16 provides the higher-precision reference. Cache reuse is disabled in the precision and batching studies to isolate their effects.

## Approach 1 Weight quantisation

**Hypothesis:** Reducing model weight storage lowers memory demand and may increase throughput on a memory-constrained machine. Kernel overhead and prompt processing may prevent proportional speedups.

**Change:** Publisher-provided FP16, Q8_0 and Q4_K_M weights, with the same architecture and tokenizer. One server slot, one client, fixed 128- and 1024-token inputs, and 64 generated tokens.

**Observed issue:** The first FP16 runs exhibited substantial system-wide active paging. Sampled process RSS alone gave a misleading memory comparison. We therefore retained the baseline and added separate disk-size, process-residency and VM-counter analysis. The report interprets speed as end-to-end behavior under the recorded memory conditions, not a pure kernel-speed measurement.

**Evidence:** `results/{fp16,q8_0,q4_k_m}_p1_*_c1_r*.json`, including before/after VM snapshots, plus the fixed quality checks.

## Approach 2 Concurrent serving and batching

**Hypothesis:** Admitting multiple active sequences can amortise work and improve aggregate throughput, at a possible cost to each user's token interval.

**Change:** One versus four server slots, and one/two/four outstanding clients. Precision, input/output lengths, batch/microbatch limits and total KV token budget remain fixed.

**Interpretation rule:** One slot with four clients is a queueing baseline. Four slots with one client checks for slot-configuration effects. This is not multi-GPU strong scaling and does not isolate continuous scheduling from every admission-policy effect.

**Evidence:** `results/q4_k_m_p{1,4}_*_c{1,2,4}_r*.json` and the throughput, TPOT and TTFT summaries.

## Approach 3 Prefix KV reuse

**Hypothesis:** A long repeated prefix should save substantial prefill, whereas unrelated inputs should produce few useful cache hits. TTFT and total output throughput need not improve by the same factor.

**Change:** Reuse disabled/enabled across short/long and unique/shared inputs, with one known slot and matching priming. The exact primed request is excluded from timing.

**Validation:** Actual reused prompt tokens come from `timings.cache_n`; the top-level `tokens_cached` field is not a hit counter. Shared prefixes can extend a few tokens into the nominally variable suffix if those tokens also match.

**Evidence:** `results/cache_{off,on}_*_r*.json`. Separate combined runs prime all four slots and then measure four-client serving. This tests in-slot reuse, not LMCache offloading or cross-slot physical prefix sharing.

## Approach 4 KV memory precision and capacity

**Hypothesis:** Quantising KV values should reduce cache payload, though the attention kernels may introduce a performance cost. A larger context budget consumes memory even when the model weights are unchanged.

**Change:** Keep Q4_K_M weights fixed; compare FP16 and Q8_0 KV representations, and launch 4096/8192/16384 total context capacities across four slots. A deliberately oversized long request probes the smallest per-slot limit. The separate Q8 KV timing runs compare against the core FP16 KV configuration.

**Interpretation rule:** Capacity launches and payload formulas do not measure unique physical memory. The KV timing extension follows the core study and has additional ordering/thermal confounding.

**Evidence:** `results/capacity_*.json`, verbose capacity logs, `results/kv_q8_long_unique_*.json`, and GGUF architecture metadata.

## Profiling and quality controls

A separate macOS CPU sampling trace is excluded from headline timing. It complements server prompt/generation timing; it does not provide GPU bandwidth or occupancy counters. The report distinguishes measured evidence from inferred bottlenecks.

The quality check uses forty natural-language tasks with the model's chat template, greedy decoding and natural stopping. Raw outputs are retained so exact-match failures can be inspected. Equal scores do not establish general model equivalence.
