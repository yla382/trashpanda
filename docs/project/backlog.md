# Backlog

What trash-panda does not do yet, grouped by subject. Nothing here is promised or scheduled.

## Speed

* The loader thread of `stage(overlap=True)` reads with plain seek-and-read, which ran at 0.25 to 0.28 GB/s against
  0.41 GB/s for the memory-mapped reads that `stream_load()` does for the same blocks (12 blocks, 5.21 GB: 18.5 to
  21.2 s against 12.7 s). Memory-mapped reads in the loader would remove most of that gap. The loader would have to open
  and keep its own mapping for the whole load, because mapping the whole file for every read charges the Windows commit
  limit (see the comment in `checkpoint.py`). What `overlap` can save on the test pipeline stays bounded by the compute
  that can overlap with the load, about 3 s, so this matters mostly for chaining. Two other parts of `overlap` are open:

    * The peak GPU memory is not remembered with `overlap=True`, because the load falls inside the measured part of the
      run. It has to be measured after the load, or with the weights subtracted.
    * The order of the weights outside the blocks (embeddings, input and output layers) in the order file, if they
      should be loaded in the order they are needed; today they are loaded before the first call.

* The number of pinned buffers as a tested option (`TRASH_PANDA_PINNED_BUFFERS`, 3 or 4 instead of 2), if the
  profile's "worker waited for a free pinned buffer" line shows the worker is held up by them.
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
* **Keeping a component loaded between two uses in one pipeline call** (a VAE that encodes the input image and decodes the result,
  with the denoiser in between). Today it is given back when the next component starts and loaded again for the second use.
  Keeping it only pays when it costs the middle model nothing: if that model streams, every GB kept is streamed again on every
  step, which is more than one reload. A rule could plan the middle model with the kept bytes reserved
  (`Coordinator.stage(reserve_vram=)`) and keep the component only when that plan is the same without it. It should key on the
  component, not on `encode` and `decode`, and the plan is made for the whole component, not for one method, so the blocks that
  stay resident for the first use may not be the ones the second use runs. A component that `generate()` calls is given back when
  the call returns, so two `generate()` calls in a row reload it too. Not measured: the time of the second load, and how many
  resident blocks both uses run. A small VAE may reload fast enough that this is not worth building. It needs a design and a
  measurement on a real image-to-image pipeline first
* **Cheaper expansion.** Reusing preallocated buffers instead of creating new tensors for every weight on every pass, and the
  int8 expansion (a float32 pass, and with ConvRot a Hadamard product), whose cost was not measured and which `fused_expand` does
  not cover
* **A cost model** that chooses between GPU, RAM and disk from measured disk and PCIe speed

## Language models

Measured on Qwen3-8B (16.4 GB in bf16) on an RTX 5070 Ti with PCIe 5.0 x16, decoding with `generate()`: a token took 229 ms
(4.4 tok/s) with 4 GB streaming from pageable memory. `pin_ram` brought it to 100 ms (10 tok/s). Storing the weights as fp8 puts
the whole model on the GPU (9.4 GB), and with `fused_expand` and `fused_matmul` a token takes 21 to 25 ms (39 to 47 tok/s in
`trash-panda chat`; see [storage dtype](../guides/storage-dtype.md)). Reading the 8 GB of fp8 weights once takes about 9 ms at
the speed of the card's memory, so a token is still two to three times that floor. The items below are what is left.

* **Where the rest of a token goes.** A profile of a token with the fp8 kernels shows the fp8 multiplication close to the memory
  bandwidth floor, so reading the weights is not where the time is left. What is left is the output layer (still bf16), about
  two thousand small kernels (norms, rotary, activations, residual additions, cache concatenation) and the CPU cost of
  launching them. The chat loop itself (the streamer thread and the live view) costs very little. A bucketed CUDA graph was
  tried outside the library and was faster, but it is not built: it needs its own decode loop, and it only works for a model
  that is fully on the GPU. Not measured: long contexts, where the copies of the cache grow. These are single runs on one
  machine.
* **Speculative decoding.** A small draft model that stays resident proposes several tokens and the large model checks them in
  one pass, so its weights are read once for several tokens. `transformers` supports it through `assistant_model=` when the two
  share a tokenizer. It helps with bf16 and fp8 alike, and the draft model has to be planned in the same VRAM budget. It is set
  aside for now. Methods that need no draft model (prompt lookup, Jacobi iteration) were tried on Qwen3-8B and gained almost
  nothing
* **Computing the RAM tier on the CPU** instead of copying it to the GPU, as llama.cpp does, for token-by-token
  generation
* **Batching for language models**, so one weight copy serves many sequences
* **Sizing the other cache layouts.** `max_context` and a staged `generate()` size the cache of a model whose layers all keep a
  full key and value per token. A model with sliding-window layers, linear attention or compressed keys (MLA) is refused with a
  message that says which one it is, because a guess would be wrong in either direction. Supporting them means working out the
  size of each: a sliding-window layer keeps at most the window, a linear-attention layer keeps a fixed state, and a compressed
  cache keeps a latent per token instead of a key and a value. Each needs a check against the cache that `transformers` really
  builds for a real model.
* **A static cache** (`cache_implementation="static"` with `max_cache_len`, or a `StaticCache` that the wrapper builds and passes
  to `generate()`), which would allocate the room instead of only keeping it free and so make the `max_context` limit hold. It is
  worth doing if a benchmark shows a gain, or if a cache made some other way runs out of VRAM.
* **Pinned weights and the prefetcher.** With `lookahead` above 0 a streamed tensor is copied through a pinned buffer of the
  pool first. When `pin_ram` has already pinned the tensor, that first copy could be skipped. `pin_ram` is off by default,
  because it reads every streamed tensor while loading, and `trash-panda chat` turns it on; whether it should be the default
  depends on how long that read takes on slower disks.
* **`trash-panda chat`.** A conversation history across messages (each message is answered on its own today), a switch for the
  thinking mode of models that have one (it is off), and a quiet load (the library prints the line about the saved block order
  while a model loads).

## Weight formats

* **Not read at all:** GPTQ, AWQ, bitsandbytes and 4-bit formats in general (for example nvfp4), GGUF and `.bin` files. A model with
  a `quantization_config` is refused with a message. GGUF could come through `llama-cpp-python` as a separate backend
* **4-bit and 8-bit weights.** They would halve the bytes read again, with the same kind of kernel and a larger loss of accuracy.
  NF4 with `bitsandbytes` or our own implementation are the two ways to get there.
* **The limits of the fp8 kernel.** It handles an `nn.Linear` with a `float8_e4m3fn` weight and one scale, for one to 16 rows of
  input (the rows kernel needs a bfloat16 or float16 compute dtype). A prompt, more than 16 rows, per-row scales, `float8_e5m2`
  weights and layers that are not an exact `nn.Linear` (a fused `qkv`, a `Conv1D`) are expanded first. A larger version of the
  rows kernel would serve prompts and bigger batches.
* **fp8 accuracy beyond one model.** The measurement is of Qwen3-8B on English text: the perplexity did not change measurably, and
  greedy replies differ from bf16 in wording. Other model families, other kinds of text (code, other languages) and a scale for
  each row instead of each matrix are untested.
* **`fused_expand` and `fused_matmul` on by default for fp8,** once more models have been tried. They are off in the library today
  and on in the chat, when it stores a model as fp8. Neither has been run on a diffusers pipeline.

## Diffusers pipelines

`TrashPandaDiffusionPipeline` (see [running a diffusers pipeline](../guides/diffusers.md)) stages the components of a pipeline
that are single forward passes: text encoders, the denoiser and the VAE. It has these limits:

* **ControlNet and other components nested inside a component** are not staged. ControlNet is an extra network that steers a
  diffusion model with a guide image (edges, pose, depth). It runs alongside the diffusion model at every denoising step, so
  both models must be loaded at the same time
* **Pipelines without a `model_cpu_offload_seq`** need `order=`, because the order of the components comes from it
* **`pipe.to(...)` and `enable_model_cpu_offload()` / `enable_sequential_cpu_offload()`** are not supported on a staged
  pipeline: the first moves only the components that are not staged, and the other two raise an error

## Transformers models

`TrashPandaModel` (see [running a transformers model](../guides/transformers.md)) loads a `transformers` model with its weights
streamed. It has these limits:

* **Weights that a model keeps in float32** (`_keep_in_fp32_modules`, for example the `wo` layers of a T5) are expanded to the
  compute dtype like the others. How the planner sizes them and how the loader handles them has to be tested on a real model
* **Tokenizers and processors** are not loaded: load them with `transformers` as usual

## Weight files and names

These apply to both wrappers.

* **Weights must be safetensors.** For a diffusers pipeline, in the layout of a `from_pretrained` folder (one file or shards with
  an index, with or without a variant such as `fp16`). For a `transformers` model, called `model`: one file, or shards with an
  index, of one variant. Other names, `.bin` and GGUF files are not read
* **A repo id with `local_files_only=True`** asks `snapshot_download` for the cached snapshot whole. With the `huggingface_hub`
  of the benchmark container, a snapshot that lacks files the wrappers never fetch (`.gitattributes`, `README.md`) is called
  incomplete, and the wrapper raises an `OSError` where the folder of the same snapshot loads fine. It was seen on
  `hf-internal-testing/tiny-sd3-pipe` (a cache entry from outside the wrapper's own fetch); whether a snapshot that the wrapper
  fetched itself does the same is not checked. Pass the folder of the snapshot until it is fixed. A fix would look for the snapshot
  in the cache and check only the files that are needed
* **Conversions that renaming cannot do.** A file whose layers the model's library would fuse or split (a fused `qkv`, experts that
  are merged) is refused, and `NameMismatch` lists the tensors and nothing is loaded. `transformers` has the operations for them
  (`WeightConverter`), and they could be applied one tensor at a time while the weights stream in.
* **Tied weights are rebuilt by the wrappers**, not by the core: `stream_load()` fills one name of a tied pair and
  `release()` breaks the tie, so a model used outside the wrappers has to tie them again
* **A buffer that the file lacks** (a rotary table, position ids) keeps the value that the model computed when it was built.
  `transformers` 5 computes these in its own initialization of a model built on the meta device, and the two were not compared
  on a model whose tables depend on its config beyond the default
* **Model definitions** are not included

## Hardware and platforms

* **Macs and other non-NVIDIA GPUs.** The prefetching (a second CUDA stream, events and pinned buffers) is CUDA-only.
  On a Mac the library should fall back to the CPU, with plain copies and no prefetching, but this has not been tested
  on a Mac yet, and the Apple GPU (`mps`) has not been tried at all. A Mac's CPU and GPU also share one memory pool,
  so splitting a model between "GPU" and "RAM" does not free anything there. A first test is planned: the unit tests and
  a small SDXL run (512 x 512, 10 steps) with and without trash-panda, to see whether it installs and runs on
  the CPU or the Apple GPU. Real Mac support, if there is demand, would be a separate piece of work (`mps`, unified memory, fp8 on
  the Apple GPU)
* **Multi-GPU support**
* **Tests on more models, GPUs and operating systems** (Linux in particular), with benchmarks published here. `TrashPandaModel` has only been run on Qwen models, and its tests that load a model need `transformers` installed

## Reliability

* Investigate sudden exits: rarely, and only when RAM is already high (about 12 GB in use on a 16 GB machine)
  before a large model is loaded, the process ends with no Python error, usually while the weights are being
  loaded. It is probably the operating system ending the process or a crash in native code, but this has not been
  confirmed. `faulthandler` is on by default now (see [settings](../reference/settings.md#diagnostics)), so a crash in
  native code prints where it happened. Next time, record the exit code (`$LASTEXITCODE` in PowerShell), and check
  whether it also happens from a clean memory state.
* An option to keep chosen blocks or weights when `final_pass()` frees a model, if a model turns out to need it. By
  default every block is freed after it runs and the weights outside the blocks are left alone. A block that runs more
  than once in a pass (weight sharing as in ALBERT, or a caller that runs the model twice in one step) would be freed
  after its first run, and a weight tied between a block and an outside layer would be shared with a layer that still
  needs it. A list of name prefixes, like `skip_prefixes`, would leave those alone. It may not be needed.

## Adapters and integrations

* **LoRA and LoKr adapters**, and other adapters, on offloaded blocks
* **A ComfyUI custom node** that loads and runs a model through trash-panda inside a ComfyUI workflow

## Project

* A final project name, and a contributor agreement before outside code is accepted.
