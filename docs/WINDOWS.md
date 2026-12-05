# Windows Intel setup and measured configuration

The Windows evidence was collected on Windows 11 with an Intel Core i7-1355U, Iris Xe integrated graphics, about 15.7 GiB recorded RAM and Python 3.13.5. The engine was llama.cpp b12893, commit `103b19e9ffff215509c9066a128dfea86cf68069`. The device logs confirm Vulkan0 and 14/29 layers offloaded. The remaining layers execute on the CPU. GPU enumeration memory is not dedicated physical VRAM.

## Analysis only

Report generation needs the saved files and analysis dependencies, without downloading models or running the server:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python.exe scripts\build_report.py
```

The final PDF is `output/pdf/HPC_LLM_Inference_Report.pdf`; source tables and audit are under `output/analysis/`. All four measured runs are read and validated.

## Future inference runs

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe scripts\setup.py --plan
.\.venv\Scripts\python.exe scripts\setup.py
.\.venv\Scripts\python.exe scripts\stepwise.py smoke
.\.venv\Scripts\python.exe scripts\stepwise.py run
.\.venv\Scripts\python.exe scripts\stepwise.py run --experiment batching --precision q4_k_m --slot-sweep
```

The pinned Windows x64 Vulkan archive is `llama-b12893-bin-win-vulkan-x64.zip`, SHA-256 `a4be553a2ab31998e68f79f6b8421b17d8823ffbea785beeef45ab73b868dc7e`, from the included official release metadata. Setup verifies the archive and weights, then installs the executable and adjacent DLLs under `vendor/llama-b12893-win-vulkan/`. A working Intel Vulkan graphics driver is required. The runner checks the selected Intel device, 14-layer allocation and enabled Flash Attention; it does not silently treat a CPU fallback as the measured GPU configuration.

The active runner now supports the same experiment interface as Mac. Its Windows backend is promoted from the saved measured source, with the current slot-sweep controls and separate Windows result pointers. The original source snapshots remain immutable. Native Windows inference has not been rerun on the Mac during consolidation; the included Windows evidence is from the colleague's two recorded runs.

The original Windows psutil and driver versions were not recorded. `requirements-windows.txt` pins psutil 7.0.0 for future runs; this is not a claim about the historical environment. See [psutil's published release](https://pypi.org/project/psutil/7.0.0/). New hardware records include the installed profiler version.

## Diagnostics and comparison limits

Windows uses psutil to collect process working set and summed per-thread user/kernel CPU-time deltas over a separate approximately five-second window. It does not collect stack frames, GPU occupancy, bandwidth or equivalent Mac paging counters. Diagnostic requests remain excluded from primary performance figures.

Compare changes against each machine's own baseline. The 29/29 Metal Mac and 14/29 Vulkan-plus-CPU Windows configurations differ in more than operating system. A cross-platform timing difference cannot identify the independent contribution of backend, CPU/GPU handoff, GPU architecture or OS. The fixed 14-layer split is a recorded control, not a tuned optimum.
