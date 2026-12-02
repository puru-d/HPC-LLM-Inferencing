# Understanding and defending this project

## What happens during one request

The tokenizer converts input text to token IDs. **Prefill** processes those input tokens, computes attention keys and values, and begins generation. **Decode** then produces one new token at a time. The first-token delay includes any queueing plus prefill. Subsequent token intervals describe the streaming experience.

The performance benchmark sends already-tokenised arrays so tokenisation time does not contaminate the engine comparison. The quality checks send normal chat messages instead.

## Why memory matters

The weights are the learned numbers used at every generation step. At small batches, loading weights can take more time than the arithmetic performed on them. Quantisation reduces their storage and traffic but introduces different arithmetic and dequantisation kernels. That is why a smaller file need not yield a proportional speedup.

The **KV cache** stores attention keys and values for prior tokens. It avoids recomputing the entire history at every decode step. Longer prompts, longer outputs and more active sequences require more KV capacity. Weight precision and KV precision are separate settings: four-bit weights do not automatically mean a four-bit KV cache.

For our architecture, the FP16 KV payload is `2 * 28 * 2 * 128 * 2 = 28,672 bytes` per stored token. At 8192 total positions, the payload is 224 MiB before runtime buffers. With four equal non-unified slots, each slot has 2048 positions. Increasing the configured capacity is a memory choice, not free model intelligence.

The Mac's CPU and GPU share physical memory. A memory number from one tool may overlap a number from another. Existing swap allocation is not evidence that every request is actively swapping.

## What batching changes

One server slot executes one request at a time. Four slots let the engine keep several sequences active. Continuous batching allows requests to join and leave during generation. A generation step can then use the model weights for multiple sequences, amortising some work.

There are three different knobs:

1. Concurrent clients: how many outstanding requests the load generator sends.
2. Server slots: how many sequences the engine admits simultaneously.
3. Batch/microbatch tokens: how much work is processed together within engine operations.

The core study varies the first two while keeping batch/microbatch limits fixed. It does not claim to have separately optimised all three. A one-slot server with four clients measures queueing. A four-slot server with four clients measures concurrent serving. Compare their aggregate throughput and per-user latency together.

## What prefix reuse changes

If requests start with the same tokens, their earlier attention computation can be reused. Put common instructions or a document first and the changing question last. Reusing a prefix reduces prefill, not the work of generating the entire answer.

Our experiment controls reuse with `cache_prompt` and reads `timings.cache_n` to verify the number of reused prompt tokens. The cache experiment uses one known slot to isolate reuse. The combined experiment primes all four slots, then lets normal scheduling select among them.

This is not a final-answer cache, external LMCache offloading, or proof of cross-slot physical KV sharing. A tiny shared prefix can give a cache hit without a meaningful speedup. Cache hit rate alone is not a user-experience metric.

## The experimental reasoning loop

For each approach, state the following in your own words:

1. **Observation:** Which measured behavior is limiting us?
2. **Hypothesis:** What mechanism could explain it?
3. **Change:** Which single variable will we alter?
4. **Control:** Which model, prompt lengths, output lengths and settings stay fixed?
5. **Result:** What moved, by how much, and with what run-to-run variation?
6. **Interpretation:** What does the evidence support? What remains unmeasured?
7. **Next approach:** What experiment would distinguish competing explanations?

Never describe an expected outcome as a measurement. A regression is useful evidence when the comparison is controlled; it does not need to be disguised as success.

## Questions likely to come up in the viva

**Why is this HPC when it runs on a laptop?** We study parallel execution, memory traffic and capacity, scheduling, profiling, latency/throughput tradeoffs and repeatable performance measurements. Hardware size does not remove those problems.

**Why not use a larger model?** The aim is controlled comparisons under an 8 GB budget. We need a higher-precision reference and enough memory for concurrent serving. Changing model size during a precision comparison would confound the result.

**Did you implement quantisation or continuous batching yourself?** No. We use the engine's implementations. Our work implements and evaluates the system configurations, workload generator, streaming measurements, resource collection and analysis.

**What is the baseline?** FP16 with one slot/client is the precision reference. Q4 with one slot is the queued-serving reference for batching. Cache reuse off is the reference for caching. Each comparison names its baseline; there is no single percentage that explains all techniques.

**Why force 64 output tokens?** Otherwise a faster run may simply have generated a shorter answer. The separate quality suite allows natural stopping. The performance prompts are synthetic, which is explicitly a limitation.

**What does your p95 prove?** It describes this small sample. With only 33 or 36 requests per cell, it is not a reliable estimate of rare production latency or an SLO guarantee.

**Is decode definitely memory-bound on this Mac?** It is a plausible hypothesis, consistent with the architecture and precision/batching effects. We lack measured GPU bandwidth counters, so we should not claim direct roofline proof.

**Did quality stay the same?** State the exact-match scores and differences, then explain the small suite's limited scope. Equal scores on forty easy tasks cannot prove equivalence on general tasks.

**Why can throughput improve while latency worsens?** Several sequences may generate more total tokens per second while each user receives tokens more slowly. Queueing and prefill interference also contribute. Throughput and per-user latency answer different questions.

**Is a four-client speedup four-GPU scaling?** No. All work stays on one M1 GPU. It is concurrent-serving behavior, not multi-device scaling.

**How could we deepen the study?** Sweep microbatch size, vary shared-prefix working-set size to study eviction, run an open-loop arrival-rate experiment, or use a cloud GPU for vLLM/LMCache plus GPU counter traces. Treat each as a separate controlled question.

**Why can our short shared-prefix test improve while the professor's short-chat LMCache example got slower?** Our experiment reuses KV already retained in a llama.cpp slot. It does not copy KV from an external CPU cache onto a discrete GPU. Offloading introduces transfer and lookup work, so its recompute-versus-copy tradeoff differs. Hardware, shared-prefix fraction and workload also differ. Both observations can be correct.

**Why did FP16 sometimes show less process RSS despite larger weights?** Process RSS does not capture all GPU allocation and memory accounting on this unified-memory system. Compression, mapped files and paging further affect residency. Use actual weight-file sizes, engine buffer allocations and VM-counter evidence together; do not infer total model memory demand from one RSS number.

## Seven-minute presentation outline

Use the generated figures and final report numbers. Keep the narrative to one research question and a small set of comparisons.

| Time | Topic |
| --- | --- |
| 0:00-0:40 | Problem, hardware budget and research question |
| 0:40-1:25 | Prefill, decode and experimental controls |
| 1:25-2:30 | Weight quantisation: speed, memory and quality |
| 2:30-3:45 | Batching curves: throughput versus user latency |
| 3:45-5:00 | Prefix reuse across workloads and verified reused tokens |
| 5:00-6:00 | Combined configuration and memory-capacity constraints |
| 6:00-7:00 | Findings, limitations and next experiment |

Before presenting, open one raw result and explain how each headline metric was derived. That is better viva preparation than memorising speedup ratios.
