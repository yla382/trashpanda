"""What transformers itself would do to the keys of a weight file: its own renaming rules for a model.

A file that an older version of `transformers` saved can name its layers differently from the model that the installed
version builds (version 5 dropped the `text_model.` level of CLIP, and nested the language model of multimodal models under
`language_model`). transformers translates the names in its own loader, which trash-panda does not use, so the same rules
are asked for here and applied to the names of the file. transformers is imported when library_renames() is called.

A tensor that transformers would fuse or split (the per-expert files of a mixture-of-experts model, which it stacks into
`experts.gate_up_proj`) cannot be paired by renaming. library_converter() builds a ConvertedCheckpoint for them, which runs
transformers' own converters on the tensors of the file."""

from __future__ import annotations

import copy
import warnings
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Tuple

import torch

from ..offload.checkpoint import Checkpoint
from .converted import Conversion, ConvertedCheckpoint


def natural_key(name: str):
    """A sort key that puts `experts.2` before `experts.10`: the digits of a dotted name count as numbers."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in name.split(".")]


def _transformers_library() -> SimpleNamespace:
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    try:
        from transformers.core_model_loading import dot_natural_key
    except ImportError:                                  # only library_converter() needs it
        dot_natural_key = natural_key
    return SimpleNamespace(get_model_conversion_mapping=get_model_conversion_mapping, WeightConverter=WeightConverter,
                           WeightRenaming=WeightRenaming, rename_source_key=rename_source_key, dot_natural_key=dot_natural_key)


def library_renames(model, file_keys: Iterable[str], library: Any = None) -> Tuple[Dict[str, str], Dict[str, str]]:
    """What transformers itself would do to the keys of a file that its loader reads into `model`:
    ({file key: new name} for the keys it renames, {file key: pattern} for the keys it would convert, which means fuse or
    split tensors: renaming cannot do that).

    The model's rules come from `get_model_conversion_mapping(model)`; each key goes through `rename_source_key()`, which
    applies every renaming, then at most one converter, then adds or takes off `base_model_prefix` according to the names
    that the model has. When the key is not a name of the model after that but was one before, it is left as it was, as the
    loader does. These are functions of transformers that other code uses too, but they are not a public API, so when they
    are missing or fail a warning says so and the result is empty: the caller goes on with the prefix rule.

    `library` is what has the four names of transformers used here, for tests."""
    try:
        lib = library or _transformers_library()
        mapping = lib.get_model_conversion_mapping(model)
        renamings = [t for t in mapping if isinstance(t, lib.WeightRenaming)]
        converters = [t for t in mapping if isinstance(t, lib.WeightConverter)]
        meta = model.state_dict()
        prefix = getattr(model, "base_model_prefix", None)
        renamed: Dict[str, str] = {}
        converted: Dict[str, str] = {}
        for key in file_keys:
            new, pattern = lib.rename_source_key(key, renamings, converters, prefix, meta)
            if new not in meta and key in meta:
                new, pattern = lib.rename_source_key(key, [], [], prefix, meta)
            if pattern is not None:
                converted[key] = pattern
            elif new != key:
                renamed[key] = new
        return renamed, converted
    except Exception as err:                         # functions of another library that are not a public API
        warnings.warn(f"trash-panda: the renaming rules of transformers could not be used for {type(model).__name__} "
                      f"({type(err).__name__}: {err}); only the names the model has, and a differing first part of a name, "
                      "are paired", UserWarning, stacklevel=2)
        return {}, {}


# The operations that library_converter() runs: they stack, join and cut tensors. The others (a permutation for rotary
# embeddings, a transposed convolution, a dequantization) are refused by name rather than guessed at.
SUPPORTED_OPERATIONS = ("MergeModulelist", "Concatenate", "Chunk", "Split")
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def library_converter(model, base: Checkpoint, library: Any = None) -> ConvertedCheckpoint:
    """`base` as `model` sees it once transformers' converters have run: a ConvertedCheckpoint (see converted.py).

    The converters come from `get_model_conversion_mapping(model)`. Each key of the file goes through `rename_source_key()`;
    the keys that a converter takes are grouped by the weight they make (its first target name), in the natural order of the
    keys (expert 2 before expert 10), which is the order the converter's operations expect. A converter then runs on the
    tensors of its group exactly as transformers' loader runs it.

    Raises NotImplementedError, naming the weight, for a converter with an operation outside SUPPORTED_OPERATIONS, and for
    sources that are not plain float32, float16 or bfloat16 tensors (fp8 or int8 weights with a scale)."""
    lib = library or _transformers_library()
    mapping = lib.get_model_conversion_mapping(model)
    renamings = [t for t in mapping if isinstance(t, lib.WeightRenaming)]
    converters = [t for t in mapping if isinstance(t, lib.WeightConverter)]
    by_pattern = {pattern: c for c in converters for pattern in c.source_patterns}
    meta = model.state_dict()
    prefix = getattr(model, "base_model_prefix", None)

    groups: Dict[str, Tuple[Any, List[Tuple[str, str]]]] = {}
    for key in sorted(base.keys(), key=lib.dot_natural_key):
        new, pattern = lib.rename_source_key(key, renamings, converters, prefix, meta)
        if new not in meta and key in meta:
            new, pattern = lib.rename_source_key(key, [], [], prefix, meta)
        if pattern is None or new not in meta:
            continue
        groups.setdefault(new, (by_pattern[pattern], []))[1].append((pattern, key))

    conversions: Dict[str, Conversion] = {}
    for first, (template, members) in groups.items():
        unsupported = [type(op).__name__ for op in template.operations if type(op).__name__ not in SUPPORTED_OPERATIONS]
        if unsupported:
            raise NotImplementedError(
                f"{first!r} is made by a conversion of transformers ({', '.join(unsupported)}) that trash-panda does not apply "
                f"yet: it runs {', '.join(SUPPORTED_OPERATIONS)} on plain float tensors")
        for _, key in members:
            if base.info(key).torch_dtype not in _FLOATS or any(key + s in base for s in ("_scale", "_scale_inv")):
                raise NotImplementedError(
                    f"{first!r} is made from {key!r}, which is stored as {base.info(key).dtype}"
                    f"{' with a scale' if any(key + s in base for s in ('_scale', '_scale_inv')) else ''}: trash-panda applies "
                    "the conversions of transformers to float32, float16 and bfloat16 tensors only")

        def convert(read, template=template, first=first, members=tuple(members)):
            converter = copy.deepcopy(template)
            for pattern, key in members:
                converter.add_tensor(first, key, pattern, lambda key=key: read(key))
            made = converter.convert(first, model=model, config=getattr(model, "config", None))
            return {name: (tensor[0] if isinstance(tensor, list) else tensor) for name, tensor in made.items()}

        conversions[first] = Conversion([key for _, key in members], convert)
    return ConvertedCheckpoint(base, conversions)
