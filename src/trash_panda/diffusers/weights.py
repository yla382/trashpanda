"""The components of a diffusers pipeline folder, from its `model_index.json`. (Finding the weight files of a component is
find_weights() in trash_panda.common.weights.)"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union


def read_pipeline_class_name(folder: Union[str, Path]) -> Optional[str]:
    """The `_class_name` of a diffusers pipeline folder's `model_index.json` (`"StableDiffusion3Pipeline"`), or None when it
    names none."""
    folder = Path(folder)
    try:
        index = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"no model_index.json in {folder}: it is not a diffusers pipeline folder") from None
    name = index.get("_class_name")
    return name if isinstance(name, str) else None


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
