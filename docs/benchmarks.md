# Benchmarks

How trash-panda compares with the standard Hugging Face way of running a model that does not fit: Hugging Face's
diffusers pipeline with the offloading options of Hugging Face accelerate. The machine is made small from the outside,
and neither tool is told a memory limit: each plans from the RAM and VRAM it sees, which is the zero-configuration case
trash-panda is built for.

## How the runs are made

**The small machine.** Every run happens in a Docker container on Linux:

* **RAM:** the container has a memory limit with no swap. [lxcfs](https://github.com/lxc/lxcfs) shows that limit in
  the container's `/proc/meminfo`, so `psutil` (which trash-panda's planner reads) and accelerate see the limit rather
  than the host's memory.
* **VRAM:** a separate process in the container holds GPU memory until only a set amount is free, so
  `torch.cuda.mem_get_info()` reports that amount. It aims at a free amount rather than a held amount, so memory the
  desktop uses on the same card is already counted. The desktop's use changes over time, so the process adjusts to
  the target again before every run (never during one), and every run starts with the same free VRAM.
* **GPU:** the container sees one GPU.
* **Network:** none, so no run can download anything; every model comes from the local Hugging Face cache.

**Each run is cold.**

* The model's files are evicted from the page cache before every run (`posix_fadvise` with `POSIX_FADV_DONTNEED`),
  and a check with `mincore` confirms that none of them is still cached, so no run reads from memory what an earlier
  run read from disk.
* Every run is a fresh process: no CUDA context, allocator pool or loaded kernel carries over.
* The modes take turns (A, B, C, A, B, C, ...), so slow drift over time does not favor one of them.
* There is no warm-up. The time is the load plus the first image, which is what a user waits for when a script runs
  once.

**What is recorded.**

* **Total time:** from the start of the load to the finished image. Loading and generating are also recorded
  separately, but they do not compare across tools: trash-panda loads each component when it first runs, so most of
  its loading falls inside the generation.
* **Peak VRAM:** the larger of two measures, since each misses something. The card's free memory at its lowest against
  the start (sampled every 50 ms) counts memory taken outside PyTorch's caching allocator, which trash-panda uses, but
  can miss a short spike. PyTorch's own peak (`torch.cuda.max_memory_allocated()`) catches every spike, but only of
  its own allocations.
* **Peak RAM:** the process's resident memory, sampled every 50 ms.
* **Failures,** with their cause: out of VRAM (a CUDA out-of-memory error) or killed (over the container's RAM limit).

**The modes.**

| Mode | What it runs |
|---|---|
| trash-panda | `TrashPandaDiffusionPipeline.from_pretrained(...)` with no plan arguments, without accelerate installed |
| diffusers `.to("cuda")` | the diffusers pipeline on the GPU, no offloading, without accelerate installed |
| accelerate: model offloading | the diffusers pipeline with `enable_model_cpu_offload()`: whole components take turns on the GPU |
| accelerate: sequential offloading | the diffusers pipeline with `enable_sequential_cpu_offload()`: every layer's weights are copied to the GPU as it runs |
| accelerate: UNet device map | the text encoders and the VAE on the GPU, the UNet's layers placed by accelerate's `infer_auto_device_map` in the VRAM still free and attached with `dispatch_model`; the layers that do not fit are copied to the GPU each time they run |

Every diffusers offloading option needs accelerate, so without it the pipeline can only be put on the GPU whole.

**Tuned rows.** A mode that fails with no settings can get a tuned row next to it, labeled as tuned. Its number is
found the way a user would find it: by trial, taking the smallest value that finishes, and the page says how many
tries it took. A tuned number holds only for the setup it was found on.

## SDXL base 1.0

One image from `stabilityai/stable-diffusion-xl-base-1.0`: 1024 x 1024, 20 steps, seed 1234, the same prompt for
every mode, bf16 compute from the fp16 weights, VAE tiling on.

The weights total about 6.9 GB: the UNet 5.14 GB, text_encoder_2 1.39 GB, text_encoder 0.25 GB and the VAE 0.17 GB.
trash-panda runs one component at a time, so what has to fit on the GPU is the largest one, the UNet, together with
its working memory: about 6.0 GB at peak. With 7 GB or more free, it keeps every block on the GPU and its time does
not change; with less, it streams some of the UNet's blocks from RAM.

The results come from two measurements. trash-panda, model offloading and sequential offloading were measured
together, 5 runs of each mode, taking turns, with trash-panda 0.3.3. The UNet device map
and diffusers `.to("cuda")` rows come from an earlier measurement with 10 runs of each mode; those modes do not use
trash-panda, and the accelerate and diffusers versions are the same.

### 9 GB of free VRAM, 16 GB of RAM

9.40 to 9.54 GB free at the start of each run.

| Mode | Settings | Finished | Total (s), avg (min to max) | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|
| trash-panda | none | 5 of 5 | **7.18** (7.09 to 7.25) | 6.00 | **6.44** |
| accelerate: model offloading | none | 5 of 5 | 8.44 (8.31 to 8.70) | 6.12 | 12.28 |
| accelerate: sequential offloading | none | 5 of 5 | 14.93 (14.81 to 15.08) | **2.67** | 11.72 |
| accelerate: UNet device map | none | 5 of 5 | 7.56 (7.47 to 7.66) | 9.20 | 12.07 |
| diffusers `.to("cuda")` | none | 4 of 5 (1 out of VRAM) | 8.08 (8.00 to 8.22) | 9.33 | 11.39 |

All five modes here were measured with 5 runs each, with trash-panda 0.3.3. The diffusers `.to("cuda")` row is from
a separate measurement in the same session, taking turns with trash-panda and model offloading; those two came out
at 7.29 s and 8.48 s there.

trash-panda, model offloading and sequential offloading made the same image. The device map and diffusers
`.to("cuda")` made another one, which differs from it by at most 1 in any pixel value.

* trash-panda kept all 30 of the UNet's blocks on the GPU. It still made the image fastest, mostly by loading in
  0.37 s against about 3 s for the device map; per step, the device map was faster (0.21 s against 0.31 s).
* The device map finished with no settings here, so it has no tuned row. A 1 GB reserve also finished.
* diffusers `.to("cuda")` fits only just: one of the five runs ran out of VRAM.

The setup is the one described under 8 GB below, apart from the free VRAM.

### 8 GB of free VRAM, 16 GB of RAM

8.32 to 8.39 GB free at the start of each run.

| Mode | Settings | Finished | Total (s), avg (min to max) | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|
| trash-panda | none | 5 of 5 | **7.17** (7.09 to 7.37) | 5.99 | **6.49** |
| accelerate: model offloading | none | 5 of 5 | 8.37 (8.22 to 8.45) | 6.11 | 11.89 |
| accelerate: sequential offloading | none | 5 of 5 | 14.70 (14.55 to 14.76) | **2.65** | 12.44 |
| accelerate: UNet device map | none | 0 of 10 (out of VRAM) | | | |
| accelerate: UNet device map | tuned: 3 GB reserve | 10 of 10 | 13.32 (13.21 to 13.44) | 7.52 | 12.16 |
| diffusers `.to("cuda")` | none | 0 of 10 (out of VRAM) | | | |

All the runs that finished made the same image.

* trash-panda made the image fastest, with about half the RAM of the accelerate modes and no settings.
* With no cap, the UNet device map fills the free VRAM with UNet layers and runs out of memory during a step. The
  reserve for the tuned row took three tries: 1 GB and 2 GB ran out of VRAM, 3 GB finished.
* With 8 GB free, every component fit on the GPU on its own, so trash-panda kept every block on the GPU and ran the
  components one at a time. This setting does not test its streaming.

**Setup.** RTX 5070 Ti (16 GB), with 8.2 to 8.5 GB free at the start of each run; a container limited to 16 GB of RAM;
the model on an NVMe drive with no read limit. Linux, NVIDIA driver 595.99.02, PyTorch 2.11.0 (CUDA 12.8),
diffusers 0.43.0, transformers 5.26.0, accelerate 1.16.0 (installed for the accelerate modes only).

### 7 GB of free VRAM, 16 GB of RAM

7.28 to 7.29 GB free at the start of each run.

| Mode | Settings | Finished | Total (s), avg (min to max) | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|
| trash-panda | none | 5 of 5 | **7.16** (7.13 to 7.19) | 6.00 | **6.46** |
| accelerate: model offloading | none | 5 of 5 | 8.33 (8.22 to 8.43) | 6.11 | 12.26 |
| accelerate: sequential offloading | none | 5 of 5 | 14.75 (14.65 to 14.91) | **2.56** | 12.06 |
| accelerate: UNet device map | none | 0 of 10 (out of VRAM) | | | |
| accelerate: UNet device map | tuned: 2 GB reserve | 10 of 10 | 13.27 (13.13 to 13.41) | 6.67 | 12.31 |
| diffusers `.to("cuda")` | none | out of VRAM (not run: it ran out with 8 GB free) | | | |

All the runs that finished made the same image.

* The reserve for the tuned row took two tries: 1 GB ran out of VRAM, 2 GB finished.
* trash-panda kept every block of the UNet on the GPU.

The setup is the same as at 8 GB.

### 6 GB of free VRAM, 16 GB of RAM

6.19 to 6.22 GB free at the start of each run.

| Mode | Settings | Finished | Total (s), avg (min to max) | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|
| trash-panda | none | 5 of 5 | **7.32** (7.27 to 7.40) | 5.91 | **7.03** |
| accelerate: model offloading | none | 5 of 5 | 8.36 (8.24 to 8.59) | 6.12 | 11.90 |
| accelerate: sequential offloading | none | 5 of 5 | 15.13 (14.63 to 16.70) | **2.69** | 11.80 |
| accelerate: UNet device map | none | 6 of 10 (4 out of VRAM) | 12.62 (12.44 to 13.10) | 5.99 | 11.87 |
| accelerate: UNet device map | tuned: 1 GB reserve | 10 of 10 | 13.50 (13.23 to 13.87) | 5.71 | 11.71 |
| diffusers `.to("cuda")` | none | out of VRAM (not run: it ran out with 8 GB free) | | | |

All the runs that finished made the same image.

* Model offloading still fits: the whole UNet and the working memory of a step took 6.12 GB at most, so it ran as at
  7 GB.
* trash-panda kept 26 of the UNet's 30 blocks on the GPU and streamed 4 from RAM.
* The reserve for the tuned row took one try: 1 GB finished. Without it, 4 of the 10 runs ran out of VRAM.

### 5 GB of free VRAM, 16 GB of RAM

4.68 to 5.25 GB free at the start of each run.

| Mode | Settings | Finished | Total (s), avg (min to max) | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|
| trash-panda | none | 5 of 5 | **9.69** (8.71 to 10.39) | 4.79 | **7.03** |
| accelerate: model offloading | none | 0 of 5 (out of VRAM) | | | |
| accelerate: sequential offloading | none | 5 of 5 | 16.48 (15.30 to 17.67) | **2.72** | 12.54 |
| accelerate: UNet device map | none | 10 of 10 | 13.66 (13.60 to 13.75) | 4.95 | 12.26 |
| diffusers `.to("cuda")` | none | out of VRAM (not run: it ran out with 8 GB free) | | | |

All the runs that finished made the same image.

* Model offloading no longer fits: it cannot split the UNet.
* trash-panda kept 8 of the UNet's 30 blocks on the GPU, the largest first, and streamed 22 from RAM. Its plan was
  the same in every run, and the time still varied from 8.71 to 10.39 s.
* The device map finished with no settings here, so it has no tuned row. Reserves of 1, 2 and 3 GB all failed.

### 4 GB of free VRAM, 16 GB of RAM

3.99 to 4.37 GB free at the start of each run.

| Mode | Settings | Finished | Total (s), avg (min to max) | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|
| trash-panda | none | 5 of 5 | **11.72** (10.28 to 13.42) | 3.45 | **7.03** |
| accelerate: model offloading | none | 0 of 5 (out of VRAM) | | | |
| accelerate: sequential offloading | none | 5 of 5 | 15.98 (14.97 to 16.71) | **2.61** | 12.59 |
| accelerate: UNet device map | none | 0 of 10 (failed) | | | |
| diffusers `.to("cuda")` | none | out of VRAM (not run: it ran out with 8 GB free) | | | |

All the runs that finished made the same image.

* trash-panda kept 5 to 8 of the UNet's 30 blocks on the GPU, the largest first, and streamed the rest from RAM. The
  number depended on the VRAM that was free when the UNet was planned, which differed from run to run.
* The device map failed in every run: accelerate left some of the UNet's layers on the CPU, and the first of them met
  an input on the GPU ("Expected all tensors to be on the same device"). Reserves of 1 and 2 GB failed too, so there
  is no tuned row.

### Other models and machines

Results with other models and on other machines will be added here.

## Earlier measurements

[BENCHMARK.md](https://github.com/yla382/trashpanda/blob/main/BENCHMARK.md) has the first measurements: single runs on
a Windows desktop with an RTX 3060, SDXL compared with the same tools, and a 12B diffusion transformer run with
trash-panda only.
