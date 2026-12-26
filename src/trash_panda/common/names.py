"""Pairing the names in a weight file with the names of a model (a transformers model, or a diffusers one).

A file that an older version of a library saved can name its layers differently from the model that the installed version
builds (`transformers` 5 dropped the `text_model.` level of CLIP, and diffusers renamed the attention layers of its VAE).
The library translates the names in its own loader, which trash-panda does not use. So the names are paired here, in this
order:

    1. the name is the model's own;
    2. the translation that the library would apply (from_transformers.library_renames() for transformers, and for
       diffusers the hook of the model, see trash_panda.diffusers.renames), given as `renames`;
    3. when that is not available (another version of the library), a first part of the name that the file or the model has
       and the other does not;
    4. a `key_map` that the caller gives goes before all of them.

Then the pairing is checked before anything is loaded: each weight of the model is filled by one tensor of the file, of the
same shape, and a tensor that the library would have to fuse or split (a conversion that renaming cannot do) is reported.
The functions work on dictionaries of names and shapes and import neither torch nor a model library; pair_model() reads a
model and a weight file and asks the rules of a library (a `renamer`, see from_transformers.py and
trash_panda.diffusers.renames) for the renames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

Shape = Tuple[int, ...]


class NameMismatch(ValueError):
    """The names of a file and of a model cannot be paired exactly. The message lists what is wrong."""


@dataclass
class Pairing:
    """Which tensor of the file fills which weight of the model.

    `names` has every file key that fills a weight, with that weight's name; `renamed` is the part of it where the two
    names differ, which is what a `key_map` needs. `unused` are file keys that fill nothing (the model does not have the
    weight: a tied copy, an old buffer), `optional` the buffers of the model that the file does not have, `checkpoint` the file seen through the conversions of
    the library (converted.py) when the library fuses or splits some tensors, None otherwise."""

    names: Dict[str, str] = field(default_factory=dict)
    renamed: Dict[str, str] = field(default_factory=dict)
    unused: List[str] = field(default_factory=list)
    optional: List[str] = field(default_factory=list)
    checkpoint: Any = None             # the ConvertedCheckpoint to read the weights from, when some were fused or split

    def key_map(self) -> Optional[Dict[str, str]]:
        """What stream_load() and plan() take as `key_map`, or None when no name has to change."""
        return dict(self.renamed) or None

    def summary(self) -> str:
        shown = ", ".join(f"{old} -> {new}" for old, new in list(self.renamed.items())[:2])
        more = f", and {len(self.renamed) - 2} more" if len(self.renamed) > 2 else ""
        text = f"{len(self.names)} tensors paired"
        if self.renamed:
            text += f", {len(self.renamed)} of them under another name (e.g. {shown}{more})"
        if self.unused:
            text += f"; {len(self.unused)} tensors of the file fill nothing (e.g. {self.unused[0]})"
        return text


def _few(items: Iterable[Any], count: int = 3) -> str:
    items = list(items)
    return ", ".join(str(item) for item in items[:count]) + (f" and {len(items) - count} more" if len(items) > count else "")


def _prefix_rename(name: str, known: Iterable[str]) -> str:
    """The name with a first part taken off that the model does not have, or put on that it has and the file does not.
    Used only when the library's own translation is not available."""
    known = set(known)
    if name in known:
        return name
    _, _, rest = name.partition(".")
    if rest in known:
        return rest
    prefixes = {n.split(".", 1)[0] for n in known if "." in n}
    for prefix in sorted(prefixes):
        if f"{prefix}.{name}" in known:
            return f"{prefix}.{name}"
    return name


SCALE_SUFFIXES = ("_scale", "_scale_inv")      # `X.weight_scale` (one scale per weight or per row), `X.weight_scale_inv` (one per block)


def scale_key_of(key: str, file_keys) -> Optional[str]:
    """The key of the scale tensor that belongs to the weight `key` (`X.weight_scale` or `X.weight_scale_inv`), or None.
    `file_keys` is anything that `in` works on (a set, a Checkpoint)."""
    for suffix in SCALE_SUFFIXES:
        if key + suffix in file_keys:
            return key + suffix
    return None


def weight_of_scale(key: str, file_keys) -> Optional[str]:
    """The key of the weight that the scale tensor `key` belongs to, or None when `key` is not the scale of a weight of the file."""
    for suffix in SCALE_SUFFIXES:
        if key.endswith(suffix) and key[: -len(suffix)] in file_keys:
            return key[: -len(suffix)]
    return None


def _is_sibling(key: str, file_keys: Iterable[str]) -> bool:
    """A tensor that belongs to another weight of the file and is read with it: the json of an int8 weight (`X.comfy_quant`)
    and a scale (`X.weight_scale` or `X.weight_scale_inv`, next to `X.weight`). The loader skips them the same way (see
    stream_load()), so they fill nothing and are not reported as unused."""
    return key.endswith(".comfy_quant") or weight_of_scale(key, file_keys) is not None


def pair_names(model_shapes: Mapping[str, Shape], file_shapes: Mapping[str, Shape], *,
               optional_shapes: Optional[Mapping[str, Shape]] = None, ties: Sequence[Sequence[str]] = (),
               renames: Optional[Mapping[str, str]] = None, converted: Optional[Mapping[str, str]] = None,
               key_map: Union[None, Mapping[str, str], Callable[[str], str]] = None) -> Pairing:
    """Pair the tensors of a file with the weights of a model, and check the pairing.

    model_shapes     {name: shape} of the weights that the file has to fill (`named_parameters()`)
    file_shapes      {key: shape} of the tensors in the file
    optional_shapes  the same for what the file may lack: the buffers
    ties             groups of names that hold one parameter (`tied_parameters()`). `named_parameters()` lists a tied weight
                     once, so a file key under another name of the group fills that one
    renames          {file key: name} that the library gives (library_renames()); converted: {file key: pattern} that it cannot
    key_map          the caller's own: a dict or a function from a file key to a name; it goes first

    Raises NameMismatch, with every problem listed, when a weight of the model is not filled, a tensor has another shape
    than its weight, two tensors fill one weight, or a tensor would have to be converted."""
    optional_shapes = optional_shapes or {}
    renames = renames or {}
    converted = converted or {}
    known = {**optional_shapes, **model_shapes}
    canonical: Dict[str, str] = {}
    for group in ties:
        main = next((n for n in group if n in model_shapes), group[0])
        for name in group:
            canonical[name] = main
    wanted = set(known) | set(canonical)

    claims: Dict[str, List[Tuple[str, bool]]] = {}                 # weight -> [(file key, found through a tied name)]
    unused: List[str] = []
    for key in sorted(file_shapes):
        if key in converted or _is_sibling(key, file_shapes):
            continue
        target = key
        if key_map is not None:
            target = key_map(key) if callable(key_map) else key_map.get(key, key)
        if target not in wanted:
            target = renames[key] if renames.get(key) in wanted else _prefix_rename(target, wanted)
        if target not in wanted:
            unused.append(key)
            continue
        via_tie = target in canonical and canonical[target] != target
        claims.setdefault(canonical.get(target, target), []).append((key, via_tie))

    problems: List[str] = []
    if converted:
        problems.append(f"{len(converted)} tensors of the file need a conversion that renaming cannot do (the library fuses or "
                        f"splits them), e.g. {_few(f'{k} ({p})' for k, p in converted.items())}")
    paired: Dict[str, str] = {}
    mismatched: List[str] = []
    ambiguous: List[str] = []
    for name, found in sorted(claims.items()):
        direct = [key for key, via_tie in found if not via_tie]
        winners = direct or [key for key, _ in found[:1]]
        if len(direct) > 1:
            ambiguous.append(f"{name} <- {_few(direct)}")
            continue
        unused.extend(key for key, _ in found if key not in winners)         # copies under another name of a tie
        key = winners[0]
        if tuple(file_shapes[key]) != tuple(known[name]):
            mismatched.append(f"{name} {tuple(known[name])} <- {key} {tuple(file_shapes[key])}")
        paired[key] = name
    if mismatched:
        problems.append(f"{len(mismatched)} tensors have another shape than their weight, e.g. {_few(mismatched, 2)}")
    if ambiguous:
        problems.append(f"{len(ambiguous)} weights are filled by more than one tensor, e.g. {_few(ambiguous, 2)}")
    missing = [n for n in model_shapes if n not in claims]
    if missing:
        problems.append(f"{len(missing)} model weights are not in the file, e.g. {_few(missing)}")
    if problems:
        raise NameMismatch("the names of the weight file do not fit the model: " + "; ".join(problems) +
                           ". Pass key_map= to name the tensors yourself.")
    return Pairing(names=paired, renamed={k: n for k, n in paired.items() if k != n}, unused=sorted(unused),
                   optional=sorted(n for n in optional_shapes if n not in claims))


Renamer = Callable[[Any, Sequence[str]], Tuple[Dict[str, str], Dict[str, str]]]


def pair_model(model, path, *, key_map=None, renamer: Optional[Renamer] = None,
               converter: Optional[Callable[[Any, Any], Any]] = None) -> Pairing:
    """The Pairing of the weight file at `path` with `model`, checked (see pair_names()); raises NameMismatch otherwise.

    `renamer(model, file_keys)` gives the renames of the model's own library as ({file key: name}, {file key: pattern of a
    conversion that renaming cannot do}): from_transformers.library_renames() for a transformers model, and for a diffusers
    model what diffusers_renames() returns with no conversions. Without one only the model's own names, and a differing first
    part of a name, are paired.

    `converter(model, checkpoint)` makes the file as the library's converters leave it (from_transformers.library_converter():
    a ConvertedCheckpoint). It is used only when the renamer reports tensors that need a conversion; the pairing is then made on
    its keys and the result has it as `checkpoint`. Without a converter those tensors are reported, as before."""
    from ..offload.checkpoint import Checkpoint
    from .meta import tied_parameters

    ck = Checkpoint(path)
    keys = ck.keys()
    renames, converted = renamer(model, keys) if renamer is not None else ({}, {})
    view = None
    if converted and converter is not None:
        view = converter(model, ck)
        ck, keys, converted = view, view.keys(), {}
    pairing = pair_names(
        {n: tuple(p.shape) for n, p in model.named_parameters()}, {k: tuple(ck.info(k).shape) for k in keys},
        optional_shapes={n: tuple(b.shape) for n, b in model.named_buffers()}, ties=tied_parameters(model),
        renames=renames, converted=converted, key_map=key_map)
    pairing.checkpoint = view
    return pairing


_UNSUPPORTED_SUFFIXES = {
    ".qweight": "GPTQ or AWQ quantization",
    ".qzeros": "GPTQ or AWQ quantization",
    ".absmax": "bitsandbytes quantization",
    ".quant_map": "bitsandbytes quantization",
}


def _config_value(config: Any, name: str) -> Any:
    return config.get(name) if isinstance(config, dict) else getattr(config, name, None)


def check_supported(file_keys: Iterable[str], quantization_config: Any = None) -> None:
    """Stop with a clear message for weights in a format that trash-panda does not read yet: only ordinary float weights
    (fp32, fp16, bf16) and fp8 with or without a scale (per weight, or per 128 x 128 block) are. A `quantization_config` of
    `fp8` with `weight_block_size` [128, 128] is the block-wise fp8 file and is let through. Raises NotImplementedError."""
    if quantization_config:
        method = _config_value(quantization_config, "quant_method")
        method = getattr(method, "value", method)
        block = _config_value(quantization_config, "weight_block_size")
        if not (method == "fp8" and block is not None and [int(b) for b in block] == [128, 128]):
            raise NotImplementedError(f"this model is quantized ({method or 'quantization_config'}): trash-panda reads float "
                                      "weights (fp32, fp16, bf16) and fp8 with a scale per weight or per 128 x 128 block, "
                                      "not other formats yet")
    for key in file_keys:
        for suffix, what in _UNSUPPORTED_SUFFIXES.items():
            if key.endswith(suffix):
                raise NotImplementedError(f"{key!r} is {what}: trash-panda reads float weights (fp32, fp16, bf16) and fp8 "
                                          "with a scale per weight or per 128 x 128 block, not this format yet")
