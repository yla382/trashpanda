"""The class argument of the two wrappers: given first, or left out and read from the model.

    TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B")      # the class, then the source
    TrashPandaModel.from_pretrained("Qwen/Qwen3-8B")                            # the source alone: the class comes from the config

A class that is given is used as it is (it can be a more specific one than the model names: an image-to-image pipeline for a
folder saved as a text-to-image one). Without it the class is the one that the model's own files name (`architectures` in
`config.json`, `_class_name` in `model_index.json`), looked up in the library, which is what `from_pretrained()` of that library
does when it is called on its auto class. Code that the model brings along (`trust_remote_code`, a custom pipeline) is not run."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Optional, Tuple, Union


def split_class_and_source(first: Any, second: Any, *, what: str) -> Tuple[Optional[type], Union[str, Path]]:
    """(the class or None, the source) from the first two arguments of a wrapper's `from_pretrained()`: `(Class, source)` or the
    source alone, which may be given as `(source)`, `(None, source)` or by keyword. `what` names the call in the messages.

    Raises TypeError when the source is missing or when the first argument is neither a class nor None and a second is given."""
    if first is None or isinstance(first, type):
        if second is None:
            raise TypeError(f"{what}: the source (a folder or a Hugging Face repo id) is missing")
        return first, second
    if second is not None:
        raise TypeError(f"{what}: {first!r} is not a class. Give the class and then the source, or the source alone")
    return None, first


def named_class(library: str, name: Optional[str], *, what: str, where: str):
    """The class `name` of `library`, which `where` (a file of the model) gave.

    Raises ValueError, saying to pass the class, when the file names none or the library has no such class (a custom class that
    comes with the model, or a library that is older than the model)."""
    if not name:
        raise ValueError(f"{what}: {where} names no class, so pass the class as the first argument")
    found = getattr(importlib.import_module(library), name, None)
    if not isinstance(found, type):
        raise ValueError(f"{what}: {where} names {name!r}, and {library} has no class of that name (a class that comes with the "
                         f"model is not run, and an older {library} may not have it). Pass the class as the first argument")
    return found
