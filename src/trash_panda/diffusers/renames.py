"""The names that a diffusers model's own hook gives to the keys of an older weight file.

A diffusers model translates the keys of a file that an older version saved in `_fix_state_dict_keys_on_load(state_dict)`
(ModelMixin): the base class renames `query`, `key`, `value` and `proj_attn` of an old attention block to `to_q`, `to_k`,
`to_v` and `to_out.0`, and a model can override the method for changes of its own. `from_pretrained()` of diffusers calls it
on the state dict that it has read. trash-panda does not read the file that way, so `diffusers_renames()` calls the same hook
on the keys, to learn what diffusers would rename without a rule of ours. It imports neither diffusers nor torch."""

from __future__ import annotations

import copy
import warnings
from collections import OrderedDict
from typing import Dict, Iterable

HOOK = "_fix_state_dict_keys_on_load"


def diffusers_renames(model, file_keys: Iterable[str]) -> Dict[str, str]:
    """{file key: the name the model gives it} for the keys that diffusers' hook of `model` renames, and nothing for the
    others. A model without the hook (not a diffusers model) has no renames.

    The hook is called on a copy of the model, because some models change themselves in it (one disables its encoder when
    the file has no encoder keys), and on a dictionary whose values are the keys themselves, so that what it moves says where
    it came from. Neither the model nor `file_keys` is changed. The hook is a private method of diffusers: when it fails or
    cannot be called on a copy, a warning says so and the result is empty, and the caller goes on with the other ways of
    pairing the names."""
    if getattr(model, HOOK, None) is None:
        return {}
    keys = list(file_keys)
    state = OrderedDict((key, key) for key in keys)
    try:
        getattr(copy.deepcopy(model), HOOK)(state)
    except Exception as err:                                 # a private method of another library: do not let it stop the load
        warnings.warn(f"trash-panda: the {HOOK}() hook of {type(model).__name__} could not be used to rename the keys of "
                      f"its weights ({type(err).__name__}: {err})", UserWarning, stacklevel=2)
        return {}
    known = set(keys)
    return {origin: new for new, origin in state.items() if isinstance(origin, str) and origin in known and new != origin}
