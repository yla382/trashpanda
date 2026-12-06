# Limitations and scope

What trash-panda does not do yet, and what is out of scope for now.

## What it does not do (yet)

* full overlap of reading and computing for disk blocks: blocks waiting in RAM and on disk are prefetched through
  pinned buffers by a background thread, two blocks ahead by default, but the drive's speed sets a floor that no
  amount of prefetching removes (see "Known issues")
* Macs and other non-NVIDIA GPUs: the prefetching (a second CUDA stream, events and pinned buffers) is CUDA-only.
  On a Mac the library should fall back to the CPU, with plain copies and no prefetching, but this has not been tested
  on a Mac yet, and the Apple GPU (`mps`) has not been tried at all. A Mac's CPU and GPU also share one memory pool,
  so splitting a model between "GPU" and "RAM" does not free anything there
* int8 / 4-bit formats (fp8 and ordinary float dtypes only)
* LoRA/LoKr adapters, multi-GPU, model definitions

## Diffusers pipelines

`TrashPandaDiffusionPipeline` (see [running a diffusers pipeline](../guides/diffusers.md)) stages the components of a pipeline
that are single forward passes: text encoders, the denoiser and the VAE. It has these limits:

* **Pipelines that generate text with a component.** Some pipelines call `generate()` on a text model (for example
  `flux2`, `ltx2`, `glm_image`, `longcat_image`, `qwenimage_layered`, `kandinsky6`, and `ernie_image` when `use_pe` is
  on, which is the default). `generate()` runs the model many times inside one call and uses its cache, which the
  staging does not handle yet
* **A component used twice** in one call is loaded again for the second use
* **ControlNet and other components nested inside a component** are not staged
* **Pipelines without a `model_cpu_offload_seq`** need `order=`, because the order of the components comes from it
* **`pipe.to(...)` and `enable_model_cpu_offload()` / `enable_sequential_cpu_offload()`** are not supported on a staged
  pipeline: the first moves only the components that are not staged, and the other two raise an error
* **Weights must be safetensors**, in the layout of a `from_pretrained` folder (one file or shards with an index, with
  or without a variant such as `fp16`)
* **Tied weights are rebuilt by the wrappers**, not by the core: `stream_load()` fills one name of a tied pair and
  `release()` breaks the tie, so a model used outside the wrappers has to tie them again
* **Tensors that renaming cannot pair** are refused: when a file keeps fused or split layers that the model's library would
  convert, `NameMismatch` lists them and nothing is loaded. A component from `transformers` with a `quantization_config`, or
  weights in a format that is not read yet, is refused as well (see below)

## Transformers models

`TrashPandaModel` (see [running a transformers model](../guides/transformers.md)) loads a `transformers` model with its weights
streamed. It has these limits:

* **Not run on a real language model yet.** The loading and the naming are tested with a stand-in library, and the text
  encoders of SDXL run through the same code inside a diffusers pipeline. Loading a language model with `TrashPandaModel` and
  calling `generate()` has not been run, and the tests that do it need `transformers` installed
* **`pipeline()` and `model.to(...)`** are not handled. `pipeline()` of `transformers` calls `model.to(device)` on a model
  whose `device` is not the one it picked, and the device that the wrapper reports by default has no index (`cuda`, where `pipeline()` picks
  `cuda:0`). Call the model and `generate()` directly
* **Weights that a model keeps in float32** (`_keep_in_fp32_modules`, for example the `wo` layers of a T5) are expanded to the
  compute dtype like the others
* **The KV cache** stays where `generate()` puts it, on the device the model runs on. The cache option of `transformers` that
  moves it to the CPU is not connected to the offloading of the weights
* **Weights must be safetensors called `model`**: one file, or shards with an index, of one variant. Other names, `.bin` and GGUF
  files are not read
* **Quantized models and some fp8 files are refused** with a message: a `quantization_config` (GPTQ, AWQ, bitsandbytes and the
  like), block-wise fp8 scales (`weight_scale_inv`) and ComfyUI quantization (`comfy_quant`). Plain float weights and fp8 with a
  scale per weight are read
* **A buffer that the file lacks** (a rotary table, position ids) keeps the value that the model computed when it was built.
  `transformers` 5 computes these in its own initialization of a model built on the meta device, and the two were not compared
  on a model whose tables depend on its config beyond the default
* **The class is passed in**: `TrashPandaModel.from_pretrained(AutoModelForCausalLM, "repo")`. It is not detected from the config
* **Tokenizers and processors** are not loaded: load them with `transformers` as usual

## Planned, but not prioritized yet

The current direction is sequential model chaining: each model of a pipeline is loaded, run and released before the
next one is planned (for example text encoder, then diffusion model, then VAE). The following are not part of that
direction, or come after it. They are planned, but not prioritized yet:

* **ControlNet**: an extra network that steers a diffusion model with a guide image (edges, pose, depth). It runs
  alongside the diffusion model at every denoising step, so both models must be loaded at the same time
* **Speculative decoding**: a small draft model proposes several tokens and the large language model verifies them in
  one pass. Both models run throughout the generation, so both must be loaded at the same time
* **GGUF models**, possibly through `llama-cpp-python` as a separate backend
* **Computing the RAM tier on the CPU** instead of copying it to the GPU, as llama.cpp does, for token-by-token
  generation
* **Batching for language models**, so one weight copy serves many sequences
* **Multi-GPU support**
* **A KV-cache budget for language models**, from the context length you intend to use
* **4-bit and 8-bit storage** (for example NF4 with `bitsandbytes`, or our own implementation), to fit more of the
  model in RAM and on the GPU and halve the traffic
* **fp8 checkpoints with block-wise scales** (the `weight_scale_inv` layout used on the Hugging Face Hub), with one
  scale per 128 x 128 block of weights. It touches the scale lookup, the expansion and the staging of the scales
* **LoRA and other adapters** on offloaded blocks
* **A ComfyUI custom node** that loads and runs a model through trash-panda inside a ComfyUI workflow
* **A memory-mapped disk tier** as an experiment: map the checkpoint once and let the operating system keep recently
  used blocks cached, instead of an explicit split between RAM and disk. To be measured against explicit read-ahead,
  because a least-recently-used cache can thrash when the model is read in a cycle
* **Starting the next model's reads behind compute in a pipeline that runs the same stages for many inputs in a row**:
  the first model of the next input would be read while the last stage of the current one computes. It goes beyond
  `preload()`, which covers one run through the stages
* **Reading the order of the blocks from the source of `forward()`** with the `ast` module, to know the order of a
  model that has never run without calling it. It fails on code that is not plain (helper methods, dynamic
  dispatch, branches that depend on the inputs), and a wrong order is prefetched with confidence, which is worse
  than the definition order. `record_order()` calls the model on the meta device instead and sees the real order
* **Cheaper expansion**: reuse preallocated buffers and fuse the fp8 to bf16 conversion and scaling, instead of
  creating new tensors for every weight on every pass
* **A cost model** that chooses between GPU, RAM and disk from measured disk and PCIe speed
* **Logging**: an optional log through Python's `logging` module, and an optional structured file (for example
  `TRASH_PANDA_LOG=run.jsonl`) with the plan, memory and timings of a run. The visualization and a comparison of two
  runs could read it

They will be built, in an order that follows what is needed. They are not part of the immediate plan.
