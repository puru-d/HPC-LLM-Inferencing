# Speaker notes and timing

Puru Dewan and GV Nikhil

The main talk is about seven minutes. Slides 13–17 are backup material for questions.

## Slide 1: High-Performance LLM Inference and Serving

Presenter: Puru Dewan. Suggested interval: 0:00–0:15.

We studied how quantisation, concurrent serving and prefix reuse change LLM inference on two laptops. Our focus is the reasoning behind each change and the latency costs that accompany throughput gains.

Sources: README.md; experiments/submission.json

## Slide 2: Hardware and experiment controls

Presenter: Puru Dewan. Suggested interval: 0:15–1:00.

The Mac has eight GiB of unified memory. Windows uses an Intel CPU and Iris Xe integrated graphics with more system RAM. The engine commit, model files and prompt arrays match. Windows offloads fourteen layers and the Mac offloads twenty-nine, so we compare these complete setups, rather than isolate an operating-system effect. Within each experiment we hold settings fixed, profile or inspect diagnostics, declare a hypothesis, change one setting and re-measure. We retain regressions. Each workload uses three repeats of twelve requests and sixty-four output tokens.

Sources: output/pdf/Mac_M1_Report.pdf, page 1; output/pdf/Windows_Intel_Report.pdf, page 1

## Slide 3: FP16 baseline and profiling

Presenter: Puru Dewan. Suggested interval: 1:00–1:40.

Prefill processes the input, while decode generates output tokens. TTFT includes queueing and prompt processing. TPOT describes the pace after the first token. On the long-input FP16 baseline, prompt processing averaged one point five eight seconds and generation averaged three point three nine seconds. These come from the engine timing fields across thirty-six requests. The separate CPU stack sample shows host waits for Metal completion. It does not prove a bandwidth limit. The larger generation interval and weight footprint motivate our first hypothesis: smaller weights may help.

Sources: output/pdf/Mac_M1_Report.pdf, page 5; experiments/runs/m1-20261204-124235/01_quantization/A0_fp16/stage_summary.json

## Slide 4: Mac quantisation

Presenter: Puru Dewan. Suggested interval: 1:40–2:25.

We keep the model, prompt lengths, output length, client load and serving slot fixed. We first try Q8 and then Q4. On long inputs Q4 raises throughput from twelve point eight seven to seventeen point two tokens per second. However, first-token latency grows from one point five eight to two point two three seconds. TPOT improves substantially. We select Q4 under our declared throughput objective, while retaining the first-token degradation. The separate forty-task sanity suite remains forty out of forty, which is a limited check rather than broad quality equivalence.

Sources: output/pdf/Mac_M1_Report.pdf, page 2; experiments/runs/m1-20261204-124235

## Slide 5: Mac concurrent serving

Presenter: Puru Dewan. Suggested interval: 2:25–3:05.

This experiment establishes a new baseline with four clients. One slot lets only one request run while the others queue. We change only the number of active slots to four. Long-input TTFT falls from thirteen point seven to four point one one seconds, and total throughput increases. But TPOT rises from roughly twenty-four to one hundred forty-three milliseconds. Each user starts sooner but receives later tokens more slowly. This is a shared-resource serving tradeoff. Four active slots do not mean four model copies or four GPUs.

Sources: output/pdf/Mac_M1_Report.pdf, page 3; experiments/runs/m1-20261204-124235

## Slide 6: Mac prefix reuse

Presenter: Puru Dewan. Suggested interval: 3:05–3:45.

Both configurations start with the same nine-hundred-sixty-token prefix primed into every slot outside timing. We enable reuse and verify the actual reused-token counts. Long shared inputs improve from nineteen point three nine to sixty-six point zero nine output tokens per second. First-token latency falls from four point one four to zero point six eight seconds. The unrelated control loses three point seven percent throughput, so caching is not a general benefit. All requests still generate sixty-four tokens. Nikhil will now show how the same comparisons behaved on Windows.

Sources: output/pdf/Mac_M1_Report.pdf, page 4; experiments/runs/m1-20261204-124235

## Slide 7: Windows quantisation

Presenter: GV Nikhil. Suggested interval: 3:45–4:10.

Windows repeats the same precision changes with its CPU and Vulkan split fixed. On long inputs, throughput grows from six point two two to eleven point one four tokens per second. Unlike the Mac, first-token latency also improves, from four point five eight to three point two five seconds. This is why we measure each phase rather than assume quantisation has the same latency effect on every backend.

Sources: output/pdf/Windows_Intel_Report.pdf, page 2; experiments/runs/win-20261204-164216

## Slide 8: Windows concurrent serving

Presenter: GV Nikhil. Suggested interval: 4:10–4:35.

Windows also keeps four clients fixed and changes one active slot to four. Long-input TTFT falls from about twenty point four seven to six point zero two seconds. The sampled queue falls from three deferred requests to zero. TPOT rises from about forty to two hundred fifty-one milliseconds. The same earlier-start and slower-streaming tradeoff appears on a different hardware configuration.

Sources: output/pdf/Windows_Intel_Report.pdf, page 3; experiments/runs/win-20261204-164216

## Slide 9: Windows prefix reuse

Presenter: GV Nikhil. Suggested interval: 4:35–5:00.

Shared-prefix reuse helps Windows as well. Long shared-input throughput grows from eleven point seven four to twenty-seven point seven seven tokens per second. TTFT falls from five point eight nine to one point zero nine seconds. Both platforms report about nine-hundred-sixty-three reused prompt tokens for shared inputs and only three for unrelated inputs. The reusable computation matches, while the elapsed performance differs.

Sources: output/pdf/Windows_Intel_Report.pdf, page 4; experiments/runs/win-20261204-164216

## Slide 10: An optimisation can shift the bottleneck

Presenter: GV Nikhil. Suggested interval: 5:00–5:40.

This is the original Mac phase chart. Q4 reduces its generation interval from three point three nine to one point four eight seconds, but prompt processing grows from one point five eight to two point two three. Windows follows a different route: both phase intervals shrink, yet prefill still becomes the larger phase with Q4. This is a shift in the dominant measured phase for this input and output length. It does not establish a GPU roofline or isolate the contribution of memory bandwidth or kernels.

Sources: output/pdf/Mac_M1_Report.pdf, page 7; output/pdf/Windows_Intel_Report.pdf, page 7; output/analysis/phase_requests.csv

## Slide 11: One, two and four active slots

Presenter: GV Nikhil. Suggested interval: 5:40–6:15.

We add two slots and rerun both endpoints as a fresh experiment on each machine. The original Mac figure is above, and the Windows long-input values are below. Four slots give the lowest TTFT on both systems. Long-input throughput peaks at four slots on Mac and two on Windows. However, the Windows two-versus-four edge is only about six percent, similar to its later reference drift. The Mac two-slot throughput decline is also smaller than its reference drift. We record these differences without claiming a statistically established optimum.

Sources: output/pdf/Mac_M1_Report.pdf, page 9; output/pdf/Windows_Intel_Report.pdf, page 9; output/analysis/reference_checks.csv

## Slide 12: Findings and limits

Presenter: GV Nikhil. Suggested interval: 6:15–6:55.

Our contribution is a controlled evaluation using the engine implementations, rather than a custom attention kernel. Quantisation improves generation, but the first-token effect differs across systems. More slots improve initial waiting while increasing each user’s token interval. Prefix reuse pays off when enough prompt computation repeats. We preserve negative results and baseline drift. The model, synthetic prompts and forty-task suite limit generalisation. The hardware and backend split differ, so the observed Mac lead is a comparison of these complete setups. Thank you. We are ready for questions.

Sources: output/pdf/HPC_LLM_Inference_Report.pdf, pages 10–11; output/analysis/audit.json

## Slide 13: Amdahl illustration

Backup slide.

Use S=(P+D)/(P+D/k). P is prompt time and D is generation time. These are engine phase sums from one-client long-input baselines. They omit other request overhead. The original Mac chart illustrates a partial-program acceleration ceiling. Actual Q4 changes both P and D. Serving slots share fixed hardware, so slot count is not processor count for an Amdahl or Gustafson scaling fit.

Sources: output/pdf/Mac_M1_Report.pdf, page 8; output/pdf/Windows_Intel_Report.pdf, page 8; https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#scaling-of-workloads

## Slide 14: Windows prefill and decode

Backup slide.

This is the original Windows phase figure. These are mean engine intervals over all thirty-six requests, distinct from the mean run medians used for client TTFT and TPOT. The larger phase changes from decode to prefill for this workload. Backend kernels and hybrid execution are plausible contributors, but the timings cannot isolate their individual effects.

Sources: output/pdf/Windows_Intel_Report.pdf, page 7; output/analysis/phase_requests.csv

## Slide 15: Windows slot follow-up

Backup slide.

Windows long-input throughput is 9.63, 11.12 and 10.50 tokens per second at one, two and four slots. TTFT falls as the queue shrinks, while TPOT rises. The cross-workload throughput score selects four slots because short-input throughput improves more. The long-input two-slot edge is about six percent and the one-slot reference drift is 6.2 percent. This is an observed tradeoff under the declared objective, not a proven universal optimum.

Sources: output/pdf/Windows_Intel_Report.pdf, page 9; output/analysis/reference_checks.csv

## Slide 16: Profiling and measurement limits

Backup slide.

Mac stack samples show host waits on Metal command completion. Windows CPU-time deltas describe host activity over a separate approximately five-second window and do not identify call stacks. Neither establishes bandwidth or occupancy. The original Windows psutil and driver versions were not recorded. Memory accounting differs and RSS is not total physical GPU memory. These limits explain why we keep causal interpretations qualified.

Sources: output/pdf/HPC_LLM_Inference_Report.pdf, pages 9–10; output/analysis/audit.json

## Slide 17: Metric definitions and reproducibility

Backup slide.

A streaming event can contain multiple token IDs, so event count is not token count. TPOT uses the interval between first and last token divided by sixty-three for a sixty-four-token output. Aggregate throughput includes all requests within the workload’s wall duration. The model and engine dependencies are pinned. The forty-task quality suite uses natural stopping and runs outside the synthetic performance benchmark. Model startup and cache priming are excluded from benchmark timing.

Sources: scripts/study.py; scripts/evidence.py; scripts/build_report.py; output/pdf/HPC_LLM_Inference_Report.pdf, page 2
