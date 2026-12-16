# Storage dtype

By default weights are kept exactly as stored in the file. Optionally, `storage_dtype="bf16"` casts waiting
weights down, and `storage_dtype="fp8"` quantizes large 2-D weights to fp8 on load (lossy; small tensors such
as norms are left alone).

## fp8 storage

fp8 (`float8_e4m3fn`) takes one byte for each weight, half of bf16. The library keeps one scale for a whole weight matrix, and only
the large 2-D `.weight` tensors are converted; norms, biases and tensors outside the blocks stay as they are. A model that
needs more than the GPU has in bf16 can need less than it has in fp8, and then nothing has to stream: Qwen3-8B is 16.4 GB in bf16
and 9.4 GB in fp8.

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B", storage_dtype="fp8")
```

### What it costs in accuracy

Measured on Qwen3-8B, against the same model in bf16, on 16,368 tokens of English text:

| | bf16 | fp8 |
|---|---|---|
| Mean loss | 2.5107 | 2.5094 |
| Perplexity | 12.313 | 12.298 |

The difference in loss, -0.0012 in fp8's favour, is about 1.3 times its standard error (0.0009), which is not a significant
difference: there is no sign of damage. At 96.6% of the positions
the two models pick the same most likely token. In greedy replies to six different prompts, five diverged from the bf16 reply
after 0 to 102 tokens, each time at a synonym ("glistening" and "tempting", "Sure!" and "Certainly!"), and one was identical. Only
the places where they diverge were read, so this says the replies are of the same quality, not that they are the same.
This was measured on one model and one kind of text; a model of another family may behave differently.

### Making it fast

Expanding the weights back to the compute dtype each time a block runs is what makes plain fp8 slow: it converts to float32,
multiplies by the scale and converts again, three passes over memory. Two settings, both off by default, remove that cost:

* `fused_expand` (`TRASH_PANDA_FUSED_EXPAND`) does the three steps in one kernel made by `torch.compile`. The values are exactly the
  same, and the expansion of one token's weights of Qwen3-8B took 30 ms instead of 178 ms.
* `fused_matmul` (`TRASH_PANDA_FUSED_MATMUL`) does not expand at all when one token is decoded. The weight of an `nn.Linear` stays
  fp8, and one Triton kernel reads it, converts it in registers and multiplies it by the input, so each weight costs 1 byte of
  memory traffic instead of about 5. The block weights of one token took 9.4 ms instead of 38.0 ms, and the product is slightly
  closer to the float32 one, since the weight is never rounded to bf16 on the way. With 2 to 16 rows of input (one token of each of
  up to 16 sequences decoded together) a second kernel multiplies them with the tensor cores and reads the weight once, so the
  step costs about as much memory traffic as one token. The chat's experimental `--branches` uses it.

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B",
                                        storage_dtype="fp8", fused_expand=True, fused_matmul=True)
```

Measured on an RTX 5070 Ti on PCIe 5.0 x16, decoding Qwen3-8B with `generate()`:

| Weights | Settings | Speed |
|---|---|---|
| bf16, 4.2 GB of it streaming | `pin_ram` | 10 tok/s |
| fp8, all on the GPU | none | 5 tok/s |
| fp8, all on the GPU | `fused_expand` | 20 tok/s |
| fp8, all on the GPU | `fused_expand`, `fused_matmul` | 39 to 47 tok/s |

Good to know:

* The kernels need CUDA, Triton (on Linux it comes with the CUDA build of PyTorch) and a C compiler. Where one is missing, or the
  kernel cannot be built, one warning is given and the weights are expanded in the usual way (`fused_expand` falls back to two
  passes over memory). The first use compiles the kernels; with empty compile caches the fused expansion alone added about a
  second to the first reply on the test machine.
* `fused_matmul` handles an `nn.Linear` with a `float8_e4m3fn` weight and one scale for the whole weight, and only when it is given
  one to 16 rows of input, which is a token of each of up to 16 sequences being decoded (the rows kernel needs a bfloat16 or float16
  compute dtype; with float32 the weight is expanded). A prompt, more than 16 rows, other kinds of layer, per-row scales and
  `float8_e5m2` weights are expanded first and multiplied as before.
* `trash-panda chat` stores a model as fp8 and turns both settings on by itself when the model would stream in its own dtype
  (`--fp8` and `--no-fp8` decide); see the [command line guide](command-line.md#trash-panda-chat).
* Neither setting has been tried on a diffusers pipeline.
