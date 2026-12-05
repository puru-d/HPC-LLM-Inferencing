# Understanding the project

## Start with one measured request

The load generator sends a token array to the local llama.cpp `/completion` API. The engine admits the request to an available slot, processes its input, generates an answer and streams token IDs back. `study.stream_request()` records when those token IDs arrive and saves the final engine timing event.

```text
stepwise.experiment()
  -> run_stage(): declare the hypothesis and fixed configuration
     -> study.server(): start one model-serving process
     -> condition_slots(): warm the serving slots outside timing
     -> study.run_cell(): send the fixed workload through client workers
        -> study.stream_request(): timestamp streamed token IDs
     -> quality(): separate natural-language sanity check
     -> profile(): separate platform diagnostic
     -> summarise(): save stage observations
  -> select a configuration under the declared objective
  -> recheck the original baseline once
```

Read one stage directory beside those functions. Begin with `experiments/runs/m1-20261204-124235/01_quantization/A0_fp16/`: its hypothesis, one raw result, stage summary and profile. Then compare A1 and A2 using the main experiment journal.

## What the measurements mean

| Measurement | Meaning and source |
| --- | --- |
| TTFT | Client time from immediately before HTTP send to the first received token ID; includes queueing, prompt processing and delivery |
| TPOT | Time between first and last output token, divided by output-token count minus one; describes streaming pace |
| Aggregate output tokens/s | All successfully generated output tokens divided by the timed workload's wall duration |
| Engine prompt time | `requests[i].final.timings.prompt_ms`, measured by the server |
| Engine generation time | `requests[i].final.timings.predicted_ms`, measured by the server |
| Queue maximum | Highest sampled deferred-request gauge; brief peaks may be missed |
| RSS and paging | Process residency plus system-wide VM activity; not a unique physical GPU-memory total |

One SSE event can contain multiple tokens. Counting events as tokens would corrupt TPOT and throughput, so the client counts actual token IDs. The tests cover that distinction and reject inconsistent engine token accounting.

## Prefill, decode and memory

Prefill processes input tokens and builds their attention keys and values. Decode generates subsequent tokens using those stored values. At small batches, repeated weight access can make memory traffic important; that is a mechanism to investigate, not a GPU-counter result from this study.

Quantisation reduces the storage of model weights. Its kernels also change, so reduced storage does not imply every phase gets faster. In the one-client long-input experiment, FP16 prompt/generation means were 1.580/3.389 seconds, versus 2.233/1.484 seconds with Q4_K_M. The larger measured phase shifted from generation to prompt processing.

The KV cache and model weights are different allocations. Four-bit weights do not imply four-bit KV. We hold KV at FP16 and total context at 8192 positions. The model's FP16 KV payload is `2 x 28 layers x 2 KV heads x 128 head dimension x 2 bytes = 28,672 bytes` per stored token: 224 MiB for 8192 positions before other buffers. The architecture is recorded in `data/gguf_metadata.json`.

## Clients, slots and batching

Four clients mean at most four requests outstanding. Slots are how many sequences the one serving process can admit at once. A one-slot server queues other clients; a four-slot server shares the same GPU across active sequences. Batch/microbatch token limits are another setting, kept fixed here.

More active sequences can improve total throughput and reduce initial queueing while worsening per-user streaming. The one/two/four-slot follow-up fixes four clients, Q4_K_M weights and reuse off. Both endpoints are measured fresh alongside two slots. These are shared-resource scheduling measurements, not multi-GPU scaling.

## Prefix reuse

Every cache-stage slot receives the same 960-token prefix before timing. Both reuse-off and reuse-on stages receive identical priming. Measured long shared prompts contain that prefix plus a varying 64-token suffix. Unrelated prompts are the control. `timings.cache_n` verifies actual reuse.

Reuse saves repeated prompt computation. It is not an answer cache, LMCache offloading, or a claim of cross-slot physical KV sharing. All timed requests still generate 64 output tokens. Under concurrency, reduced prompt work may also change generation interference, so improved TPOT is not proof of a faster decode kernel.

## Reading a result without overclaiming

For each comparison, identify its baseline, previous profile, hypothesis, single changed setting, fixed workload, numerical changes and final decision. Higher throughput and lower latency are different objectives. A throughput-selected configuration need not be the best interactive configuration.

Reference rechecks reveal some drift. Three within-stage repetitions do not eliminate stage-order, thermal or background-load effects. The forty easy quality tasks do not establish broad answer-quality equivalence. Synthetic token arrays control lengths but do not represent all real conversations.

The Amdahl illustration assumes only generation accelerates while prompt time remains fixed. Actual quantisation changed both phases. Its curve explains a partial-program limit; it is not a prediction of measured Q4 speedup. See [the phase and slot guide](PHASES_AND_SLOTS.md) for the arithmetic and raw timing paths.

## Compare the platforms carefully

The main and slot experiments were repeated on Windows Intel CPU + Iris Xe Vulkan, with 14/29 layers offloaded. Mac uses Metal with 29/29 offloaded. Inputs, weight manifests and declared settings match, while backend and execution split differ. Use the consolidated tables for observed whole-setup comparisons, and each platform's own baseline for technique gains. Different outcomes, such as the direction of TTFT under quantisation or the long-input slot-throughput peak, are part of the analysis. The final builder validates all four runs and recomputes their raw metrics before generating its tables.
