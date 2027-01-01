# Milestones

## Milestone 1: Placing and loading a model (0.0.2 to 0.0.4) - Completed

- Meta-device model creation, with weights read tensor by tensor from one file or from shards (`stream_load()`) ✅
- `plan()` decides where each block lives (GPU, RAM or disk), automatically or by hand ✅
- Disk reads seek and read only the bytes they need ✅
- RAM blocks stay file-backed, so the operating system can drop and re-read them instead of paging them out ✅

## Milestone 2: Streaming blocks through the GPU (0.0.5 to 0.0.12) - Completed

- Prefetching on a second CUDA stream: the next block is copied while the current one computes ✅
- Pinned buffers, filled by a background thread, so the copy is truly asynchronous ✅
- Disk blocks read ahead of time straight into the pinned buffers ✅
- A look-ahead queue with back-pressure, so staged blocks cannot pile up in VRAM ✅
- `activation_vram` and `measure_activation_vram()` replace a fixed headroom guess ✅
- The planner counts pinned buffers at the size PyTorch really gives them, and warns when a plan would spill into shared memory ✅

## Milestone 3: One model at a time, then a pipeline (0.0.13 to 0.1.0) - Completed

- `stage()` builds, plans, loads, runs and gives back one model, and `release()` frees its memory ✅
- `final_pass()` frees blocks as the last pass runs, and `release_gpu()` / `restore_gpu()` free VRAM between calls ✅
- `overlap=True`, `order=` and `record_order()`: weights load in the order the blocks run, while the model already runs ✅
- `preload()` loads the next model into the memory the running one gives back ✅
- An adaptive look-ahead that follows the measured pass time ✅
- `Coordinator`: the models of a pipeline run one after another with one shared pinned pool ✅

## Milestone 4: Command line and trace viewer (0.2.0 to 0.2.4) - Completed

- `trash-panda plan` shows where each block would live on this machine, without loading the model ✅
- `trash-panda info`, `hardware` and `config` show the checkpoint, the machine and the settings ✅
- Plans can be made from a checkpoint alone, with the block groups found from the key names ✅
- `TRASH_PANDA_TRACE=1` records a run, and `trash-panda trace` replays it in the browser: blocks moving between tiers, waits, a timeline and memory over time ✅
- `faulthandler` is on by default, so a crash in native code says where it happened ✅

## Milestone 5: Hugging Face wrappers (0.3.0 to 0.3.5) - Completed

- `TrashPandaDiffusionPipeline`: the large components of a `diffusers` pipeline run in stages, from a folder or the Hub ✅
- `TrashPandaModel`: a `transformers` model with streamed weights, including `generate()` ✅
- File names are paired with model names by each library's own rules, and checked before anything loads ✅
- Shared code for both wrappers in `trash_panda/common/` ✅
- `reserve_vram`, `max_context` and `max_batch` keep room for a language model's KV cache ✅
- New low-VRAM defaults, benchmarked on SDXL against Hugging Face's offloading ✅

## Milestone 6: Compact weight formats (0.3.4) - Completed

- fp8 weights, with and without scales, stay one byte per weight in every tier ✅
- ComfyUI `int8_tensorwise` files, with and without ConvRot, are read the same way ✅
- Weights are expanded to the compute dtype one block at a time, on the compute device ✅

## Milestone 7: Language models on a small GPU (0.4.0 to 0.4.3) - Completed

- `pin_ram` reads streamed weights into page-locked memory, so they copy at the speed of the bus ✅
- A fused fp8 expansion and a fused fp8 multiplication (Triton kernels, one to 16 rows of input), so a block's weights are read once as fp8 ✅
- `trash-panda chat`: lists the models in the Hugging Face cache, downloads one after you confirm its size, and streams its weights through the GPU ✅
- Stores a model as fp8 when it would otherwise stream ✅
- An experimental `--branches` mode that answers some messages as several parts at once ✅

## Milestone 8: Text generation in staged diffusers pipelines (0.4.4 to 0.4.7) - Completed

- A staged component that is called through `generate()` is loaded for the whole call and released after it ✅
- Room for the KV cache is reserved from the prompt length plus `max_new_tokens`, using the sizing `TrashPandaModel` already has ✅
- Pipelines that use `generate()` only optionally (for example `ltx2`, where prompt enhancement is a flag) run with the feature off, and the limitations say so ✅
- One real pipeline from the list (`flux2`, `ltx2`, `glm_image`, `longcat_image`, `qwenimage_layered`, `kandinsky6`, `ernie_image`) is run end to end with generation on ✅
- Cache layouts that cannot be sized (sliding window, compressed keys) are refused with a clear message ✅

## Milestone 9: Closing the limits of the two wrappers (0.4.8 to 0.4.11) - Completed

- `TrashPandaDiffusionPipeline` and `TrashPandaModel` pick the pipeline or model class from the model (`model_index.json`, the config), so the class argument can be left out ✅
- `TrashPandaModel` works with `pipeline()` and `model.to(...)`: the device has an index, and `to()` only warns ✅
- ComfyUI `int8_tensorwise` files are read through both wrappers ✅
- fp8 checkpoints with block-wise scales (`weight_scale_inv`, one scale per 128 x 128 block) are read ✅
- Checkpoints with the same file name no longer overwrite each other's order file when `order_file_destination` is shared ✅

## Milestone 10: Loading more real models (0.4.12 to 0.4.16) - Completed

- Weights that a model keeps in float32 (`_keep_in_fp32_modules`) and buffers that the file lacks are checked on a real model: it runs and gives the same output as plain `transformers` ✅
- `max_context` and a staged `generate()` size the cache of a model with sliding-window layers, checked against the cache that `transformers` builds for a real model (linear attention and compressed keys stay refused) ✅
- Files whose layers the model's library fuses or splits (a fused `qkv`, merged experts) load: the conversions are applied one tensor at a time while the weights stream in ✅
- A repo id with `local_files_only=True` loads a cached snapshot that lacks files the wrappers never fetch (`.gitattributes`, `README.md`) ✅
- ControlNet, and other components nested inside a component, run in a staged pipeline next to the diffusion model ✅

## Milestone 11: Checking what was only tested with stand-ins (0.4.17 to 0.4.18) - Completed

- A real ControlNet checkpoint runs through `staged=` and gives the same output as plain `diffusers` ✅
- A list of ControlNets (`MultiControlNetModel`) is staged, each net a member of the group with the denoiser ✅
- `staged=` takes a Hub repo id as well as a folder ✅
- A real diffusers model that keeps weights in float32 (a Wan, Flux or SD3 transformer) runs through the wrapper and gives the same output as plain `diffusers` ✅
- A model whose every layer slides (Mistral) and a model with chunked attention have their cache sized and checked against the cache that `transformers` builds, with `max_batch` above 1 ✅
- A mixture-of-experts model with bf16 files, and a converter that splits (`Chunk` or `Split`), load through the real library ✅
- A real model runs on the CPU with no CUDA, on this machine ✅

## Milestone 12: Two GPUs and adapters - Planned

- A model runs with its blocks spread over two GPUs
- LoRA and LoKr adapters, and other adapters, work on offloaded blocks
