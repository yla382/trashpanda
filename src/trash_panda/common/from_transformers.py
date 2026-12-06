"""What transformers itself would do to the keys of a weight file: its own renaming rules for a model.

A file that an older version of `transformers` saved can name its layers differently from the model that the installed
version builds (version 5 dropped the `text_model.` level of CLIP, and nested the language model of multimodal models under
`language_model`). transformers translates the names in its own loader, which trash-panda does not use, so the same rules
are asked for here and applied to the names of the file. transformers is imported when library_renames() is called."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Tuple


def _transformers_library() -> SimpleNamespace:
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    return SimpleNamespace(get_model_conversion_mapping=get_model_conversion_mapping, WeightConverter=WeightConverter,
                           WeightRenaming=WeightRenaming, rename_source_key=rename_source_key)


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
