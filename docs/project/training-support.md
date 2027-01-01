# Training support

Status: brainstorm notes, not a plan. Nothing here is built, measured or in `milestone.md` or `backlog.md`. All numbers are rough estimates from memory of how training behaves, not measurements on this library.

## Why

trash-panda is memory management for AI inference. Training is the other half of the same problem: a model that does not fit on the GPU for training is the same kind of problem as one that does not fit for inference. The aim is the same as for inference:

- **Fit** models that do not fit in VRAM.
- **Run as fast as the hardware allows.** Offloading is a cost to keep small, not a goal.

Both hold together. A model that fits entirely uses no offload and should run at the speed of plain PyTorch. A model that is too big offloads only what it has to.

## Where the memory goes

Training holds four things, not one:

| Item | Notes |
|---|---|
| Weights | Master copy (fp32 or bf16) plus the compute copy. |
| Gradients | One per trainable parameter. |
| Optimizer state | Adam keeps two values per parameter. In fp32 the total is about 16 bytes per parameter before activations. |
| Activations | Grow with batch size and sequence length. |

The planner has to divide these among GPU and CPU RAM, where inference divides only weights (plus the KV cache reserve).

## What has to be built

In order of dependency:

1. **Backward through streamed blocks.** Each block is loaded, run forward, and released, then loaded again for its backward pass. This is activation checkpointing per block. The plan, the coordinator and the look-ahead need a reverse order.
2. **Master weights on the CPU.** The checkpoint is read-only today. Training needs writable master weights in CPU RAM and a compute copy sent to the GPU.
3. **Gradient flow back.** Each block's gradients go to a pinned CPU buffer as soon as its backward finishes, with accumulation across micro-batches.
4. **A CPU optimizer.** The Adam step runs on the CPU, ideally per block and overlapped with the GPU work on later blocks. An 8-bit state option reduces RAM and bandwidth. Global gradient clipping needs a norm across all blocks, which complicates per-block updates.
5. **A training reserve.** A sizing function for activations (batch, sequence length), the counterpart of `kv_cache_bytes()`.
6. **Construction from a configuration.** The wrappers start from a checkpoint file. Training from scratch builds the model from a config and initialises it without materialising everything on the GPU.
7. **Loss memory.** With a large vocabulary, the logits (sequence times vocabulary) can exceed a small model's blocks. A chunked cross-entropy avoids it.
8. **Checkpointing and resume.** Weights, optimizer state, the step and the random state.
9. **Adapters.** LoRA and similar, where only the adapter has gradients and optimizer state. This is the smallest step and is shared with the adapter bullet of milestone 12.

The forward half already exists: block finding, streaming with overlap, the pinned pool, the coordinator and the planner.

## Speed

Training suits streaming better than token-by-token decoding. In decoding, every weight moves for very little compute. In training, a block's weights are reused across every token in the batch.

Rough estimate: a step moves about 6N bytes over the PCIe link (weights up twice, gradients down once, in bf16, N being the parameter count) and does about 6N times T FLOPs for T tokens. That is about T FLOPs per byte. With a GPU near 50 TFLOPs and a link near 25 to 50 GB/s, the two balance at roughly 1,000 to 2,000 tokens per step. Micro-batches of a few thousand tokens should hide the transfers behind compute. This needs measuring.

Levers:

- **Overlap everything.** Prefetch the next block going forward and the previous one going backward, copy gradients down while the next block computes, run the CPU optimizer on finished blocks while the GPU continues.
- **Keep as many blocks resident as fit.** Resident blocks skip transfers, and their optimizer can stay on the GPU.
- **Choose per block between recomputing and saving activations.** Recompute costs FLOPs, saving to the CPU costs PCIe. The planner can pick the cheaper one from measured speeds.
- **Gradient accumulation.** The optimizer step runs once per many micro-batches. At 1B parameters a step touches about 16 GB of RAM, so the cost is a fraction of a second and disappears when amortised and overlapped.
- **Smaller bytes.** bf16 gradients, an 8-bit optimizer state, later fp8 compute.
- **Fused kernels.** Chunked cross-entropy, fused Adam, `torch.compile` where it pays.

The measures of success are model FLOPs utilisation (the fraction of the GPU's peak FLOPs used) and GPU idle time. For a model that fits, the target is plain PyTorch's speed with no overhead. For one that does not fit, the target is to stay close to it.

## Architecture: core first, wrappers later

Training follows the pattern of inference:

- **Core.** Training-mode memory management for any `nn.Module`: streamed forward and backward, gradients to the CPU, optimizer state and activations. It installs on a module the way the offload does today, and it does not depend on a model library.
- **The user's loop stays theirs.** `loss.backward()` and `optimizer.step()` are called as usual, and the core decides where things live. A plain PyTorch loop and other trainers (Hugging Face's `Trainer`, for example) work because none of them needs to know.
- **Wrappers later.** The transformers and diffusers wrappers call the same core, so they get training memory management the way they get inference memory management, with no change for the user.
- **A thin trainer on top of the core,** for plain modules. It takes an architecture, data and a loss, and runs the loop: batching, accumulation, schedule, logging, saving. It stays small because the core does the heavy work.

Hugging Face already provides a one-line trainer for transformers models, so a second one for them adds little. The value is in the memory handling underneath. (Hugging Face's `Trainer` is believed to depend on `accelerate`, which this project avoids. How much it needs is not checked.)

### Sketch of the trainer

Invented names, to show the shape only:

```python
from trash_panda import Trainer

model = MyModel(config)                  # plain PyTorch architecture
Trainer(model, data, max_vram="12GB").fit()
```

Defaults that remove boilerplate: the planner picks micro-batch size and activation strategy; `max_vram` is the only memory argument; one save file holds weights, optimizer state and the step, and resuming picks up where it stopped; chunked loss and mixed precision are on by default.

## Generality across model types

The memory side is already general, because blocks are found from the model. Model types differ in three things, and they stay separate from the memory machinery:

1. **The objective.** Next-token prediction for a causal language model, noise or flow prediction for a diffusion denoiser, a classification or contrastive loss for others.
2. **The data format.** Packed text, image and caption pairs, and so on.
3. **What is trainable and what is frozen.** The whole language model, or only the denoiser with a frozen text encoder and VAE.

Possible shape:

- The trainer infers a default task from the model class where it can. Otherwise it takes a function `loss(model, batch)` that returns a scalar. The library only needs the forward to run under streaming and the scalar to backpropagate.
- Data recipes per modality, small and pluggable: text files tokenized and packed, image folder with captions resized and encoded.
- Setups with several interacting models (adversarial training, reinforcement learning) stay on the custom-loop route.

### Diffusion model pipelines

The text encoders and the VAE are frozen. The staged path can run them once to cache embeddings and latents, and then only the denoiser trains on the cached values. That saves GPU memory and time on every step, and it builds on the staged pipelines that exist. Fine-tuning a denoiser is usually done with an adapter, so it depends on item 9 above.

## Open questions

- How the trainer learns the loss of an arbitrary architecture (a required function, with a default for the language-model case).
- What `data` means: a dataset or dataloader, or also a folder of text with a tokenizer.
- Whether a model is plain PyTorch or a config-based class, which changes how blocks are found.
- How global gradient clipping works with per-block optimizer updates.
- What a training plan looks like and how it is shown (the counterpart of `trash-panda plan`).
- What is measured first: the sustained training throughput of the GPU, and the cost of loading a block twice per step.
- How much of Hugging Face's `Trainer` works on top of the core without `accelerate`.

## Relation to existing work

- Adapters on offloaded blocks (milestone 12, second bullet) are the smallest first step.
- The planner's reserve (`reserve_vram`, `kv_cache_bytes()`) is the model for a training reserve.
- The staged pipeline path is the model for cached encoders in diffusion training.
- The reference for correctness is the same as for inference: the same plain module trained with plain PyTorch should give a matching loss curve.
