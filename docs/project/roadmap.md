# Roadmap

Model chaining is built: `stage()` loads, runs and releases one model, `preload()` loads the next model while one runs,
and a `Coordinator` runs a whole pipeline with one pinned pool (see [running a
pipeline](../guides/running-a-pipeline.md)). The items below are what is left around it, roughly in the order they are
planned. Nothing here is promised or scheduled.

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

## LLM support

Measured on Qwen3-8B (16.4 GB in bf16) on an RTX 5070 Ti with PCIe 5.0 x16, decoding with `generate()`: a token took 229 ms
(4.4 tok/s) with 4 GB streaming from pageable memory. `pin_ram` brought it to 100 ms (10 tok/s). Storing the weights as fp8 puts
the whole model on the GPU (9.4 GB), and with `fused_expand` and `fused_matmul` a token takes 21 to 25 ms (39 to 47 tok/s in
`trash-panda chat`; see [storage dtype](../guides/storage-dtype.md)). Reading the 8 GB of fp8 weights once takes about 9 ms at
the speed of the card's memory, so a token is still two to three times that floor. The items below are what is left.

* **Where the rest of a token goes.** Nothing has been profiled since the multiplication stopped expanding its weights. What is
  left of the roughly 25 ms is not measured: the output layer and the embeddings (about 1.2 GB each, still in bf16), the kernel
  launches (2,234 per token in the bf16 profile) and the Python of the hooks that wrap each block, attention, and `generate()` itself. A profile of
  this path comes first; CUDA graphs would help only if the launches turn out to be the cost, and the hooks that swap weights
  make them hard.
* **Speculative decoding.** A small draft model that stays resident proposes several tokens and the large model checks them in
  one pass, so its weights are read once for several tokens. `transformers` supports it through `assistant_model=` when the two
  share a tokenizer. It helps with bf16 and fp8 alike, and the draft model has to be planned in the same VRAM budget.
* **The limits of the fp8 kernel.** It handles an `nn.Linear` with a `float8_e4m3fn` weight and one scale, for one to 16 rows of
  input (the rows kernel needs a bfloat16 or float16 compute dtype). A prompt, more than 16 rows, per-row scales, `float8_e5m2`
  weights and layers that are not an exact `nn.Linear` (a fused `qkv`, a `Conv1D`) are expanded first. A larger version of the
  rows kernel would serve prompts and bigger batches.
* **fp8 accuracy beyond one model.** The measurement is of Qwen3-8B on English text: the perplexity did not change measurably, and
  greedy replies differ from bf16 in wording. Other model families, other kinds of text (code, other languages) and a scale for
  each row instead of each matrix are untested.
* **`fused_expand` and `fused_matmul` on by default for fp8,** once more models have been tried. They are off in the library today
  and on in the chat, when it stores a model as fp8. Neither has been run on a diffusers pipeline.
* **4-bit weights.** They would halve the bytes read again, with the same kind of kernel and a larger loss of accuracy.
* **Pinned weights and the prefetcher.** With `lookahead` above 0 a streamed tensor is copied through a pinned buffer of the
  pool first. When `pin_ram` has already pinned the tensor, that first copy could be skipped. `pin_ram` is off by default,
  because it reads every streamed tensor while loading, and `trash-panda chat` turns it on; whether it should be the default
  depends on how long that read takes on slower disks.
* **`trash-panda chat`.** A conversation history across messages (each message is answered on its own today), a switch for the
  thinking mode of models that have one (it is off), and a quiet load (the library prints the line about the saved block order
  while a model loads).

## Compatibility

* **The rest of the KV-cache budget.** `max_context` keeps room for the cache of a model whose layers all keep a full key and
  value per token. Two parts are open: sizing the other layouts (sliding-window layers, linear attention, compressed keys),
  which are refused today, and a static cache (`cache_implementation="static"` with `max_cache_len`, or a `StaticCache` that the
  wrapper builds and passes to `generate()`), which would allocate the room instead of only keeping it free and so make the
  limit hold. It is worth doing if a benchmark shows a gain, or if a cache made some other way runs out of VRAM.
* **Weights kept in float32 (`_keep_in_fp32_modules`).** Some models keep chosen weights in float32 whatever the dtype of
  the rest. How the planner sizes them and how the loader handles them has to be tested on a real model.
* **`model.to(...)` and `pipeline()` of `transformers`** on a streamed model. `pipeline()` calls `model.to(device)` unless the
  model's `device` equals the one it picked, so the device that the wrapper reports needs an index, and `to()` needs to do
  nothing but warn, as it does on a [diffusers pipeline](../guides/diffusers.md).
* **Conversions that renaming cannot do.** A file whose layers `transformers` would fuse or split (a fused `qkv`, experts that
  are merged) is refused today, with the list of tensors. `transformers` has the operations for them (`WeightConverter`), and
  they could be applied one tensor at a time while the weights stream in.
* **Detecting the class.** `TrashPandaModel.from_pretrained(AutoModelForCausalLM, "repo")` and
  `TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "repo")` take the class as an argument. `transformers`
  picks it from the config (`AutoModel`) and `diffusers` from `model_index.json` (`DiffusionPipeline`), and the classes could do the
  same, with the argument left out.
* **The pipelines that call `generate()`** on one of their components, and the other limits of the [diffusers
  wrapper](limitations.md#diffusers-pipelines).

## Reliability and project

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
* Tests on more models, GPUs and operating systems (Linux in particular), with benchmarks published here. A first
  test on a Mac is planned: the unit tests and `examples/sdxl_benchmark.py --size 512 --steps 10` in the baseline and
  trash-panda modes, to see whether it installs and runs on the CPU or the Apple GPU. Real Mac support, if there is
  demand, would be a separate piece of work (`mps`, unified memory, fp8 on the Apple GPU).
* A final project name, and a contributor agreement before outside code is accepted.
