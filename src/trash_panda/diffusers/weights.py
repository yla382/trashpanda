"""Finding the weight files of a model in a Hugging Face style folder (a diffusers component or a transformers model).

A folder holds the weights under one of a few names, and a `variant` ("fp16", "ema") puts its name before the file type:

    diffusion_pytorch_model.safetensors               model.safetensors
    diffusion_pytorch_model.fp16.safetensors          model.fp16.safetensors
    diffusion_pytorch_model.safetensors.index.json    model.safetensors.index.json         (sharded)
    diffusion_pytorch_model.safetensors.index.fp16.json                                    (sharded, a variant)

Checkpoint() given the folder would take every `.safetensors` file in it, the variants together, so the file or the
index to read is chosen here and handed to Checkpoint() by name."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

STEMS = ("diffusion_pytorch_model", "model")        # the file names of a diffusers component and of a transformers model
_OTHER_FORMATS = (".bin", ".pt", ".pth", ".ckpt", ".gguf")


def _single(stem: str, variant: Optional[str]) -> str:
    return f"{stem}.{variant}.safetensors" if variant else f"{stem}.safetensors"


def _index(stem: str, variant: Optional[str]) -> str:
    return f"{stem}.safetensors.index.{variant}.json" if variant else f"{stem}.safetensors.index.json"


def _variants(names: Sequence[str], stems: Sequence[str]) -> List[str]:
    """The variants that the files of the folder are for: the part of a name between the stem and the file type."""
    found = set()
    for stem in stems:
        s = re.escape(stem)
        patterns = (
            rf"{s}\.([^.]+?)-\d{{5}}-of-\d{{5}}\.safetensors",          # a shard of a variant: before the next one, which it fits too
            rf"{s}\.([^.]+)\.safetensors",                              # a single file of a variant
            rf"{s}\.safetensors\.index\.([^.]+)\.json",                 # the index of a sharded variant
        )
        for name in names:
            for pattern in patterns:
                match = re.fullmatch(pattern, name)
                if match:
                    found.add(match.group(1))
                    break
    return sorted(found)


def find_weights(folder: Union[str, Path], variant: Optional[str] = None, stems: Sequence[str] = STEMS) -> Path:
    """The weight file of a model folder, or the index json of its shards: what to hand to Checkpoint() or stream_load().

    `variant` is "fp16", "ema" and so on, or None for the plain weights. For each name in `stems` (a diffusers component
    is `diffusion_pytorch_model`, a transformers model is `model`) a single file is looked for first and then the index
    of a sharded model; both hold the same weights. A path that is a file already is returned as it is.

    Raises FileNotFoundError when nothing matches, and says why: which variants the folder has, that only the plain weights
    are there, or that the weights are in a format that is not read (only safetensors are)."""
    path = Path(folder)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"no weights: {path} is not a file or a folder")
    variant = variant or None
    names = sorted(p.name for p in path.iterdir() if p.is_file())
    for stem in stems:
        for name in (_single(stem, variant), _index(stem, variant)):
            if name in names:
                return path / name

    available = _variants(names, stems)
    plain = [n for stem in stems for n in (_single(stem, None), _index(stem, None)) if n in names]
    if variant and available:
        raise FileNotFoundError(f"no '{variant}' weights in {path}: the variants there are {available}")
    if variant and plain:
        raise FileNotFoundError(f"no '{variant}' weights in {path}: only the plain weights ({plain[0]}) are there, "
                                "so leave the variant out")
    if available:
        raise FileNotFoundError(f"no plain weights in {path}, only the variants {available}: pass variant=")
    other = [n for n in names if n.endswith(_OTHER_FORMATS)]
    if other:
        raise FileNotFoundError(f"no safetensors weights in {path}: only safetensors are read, and the folder has {other[:3]}")
    raise FileNotFoundError(f"no safetensors weights in {path}: looked for {', '.join(stems)}")


def read_model_index(folder: Union[str, Path]) -> Dict[str, Tuple[str, str]]:
    """The components of a diffusers pipeline folder: {name: (library, class name)}, in the order of `model_index.json`.

    Only the entries that have a folder of their own are listed, so an entry that is null (a component the pipeline was
    saved without) and the keys that start with an underscore (`_class_name`, `_diffusers_version`) are left out. A
    component with no weights, such as a tokenizer or a scheduler, is listed too: ask find_weights() for the ones that
    are models."""
    folder = Path(folder)
    try:
        index = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"no model_index.json in {folder}: it is not a diffusers pipeline folder") from None
    found: Dict[str, Tuple[str, str]] = {}
    for name, entry in index.items():
        if name.startswith("_") or not isinstance(entry, (list, tuple)) or len(entry) != 2 or not all(entry):
            continue
        if (folder / name).is_dir():
            found[name] = (entry[0], entry[1])
    return found
