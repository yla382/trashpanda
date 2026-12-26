"""A stand-in for the parts of transformers that the wrapper uses, so that the tests need no transformers."""

import sys
import types
from types import SimpleNamespace


class Renaming:
    """Stand-in for WeightRenaming: a key that starts with `old` gets `new` instead."""

    def __init__(self, old, new):
        self.old, self.new = old, new


class PermuteForRope:
    """An operation that trash-panda does not apply (its name is what is checked)."""


class Converter:
    """Stand-in for WeightConverter (a different class from Renaming, as in transformers): fuses or splits tensors."""

    def __init__(self, old, new):
        self.old, self.new = old, new
        self.source_patterns, self.target_patterns, self.operations = [old], [new], [PermuteForRope()]


def rename_source_key(key, renamings, converters, base_model_prefix=None, meta_state_dict=None, reverse=False):
    """The rules of transformers' function in a short form: every renaming, at most one converter, then the base prefix put on
    or taken off according to the names of the model."""
    for rule in renamings:
        if key.startswith(rule.old):
            key = rule.new + key[len(rule.old):]
    pattern = None
    for rule in converters:
        if key.startswith(rule.old):
            key, pattern = rule.new + key[len(rule.old):], rule.old
            break
    if base_model_prefix is not None and meta_state_dict is not None:
        if key.startswith(f"{base_model_prefix}.") and key[len(base_model_prefix) + 1:] in meta_state_dict:
            key = key[len(base_model_prefix) + 1:]
        elif f"{base_model_prefix}.{key}" in meta_state_dict:
            key = f"{base_model_prefix}.{key}"
    return key, pattern


def library(rules=()):
    """What names.library_renames() takes as `library`."""
    return SimpleNamespace(get_model_conversion_mapping=lambda model: list(rules), WeightRenaming=Renaming,
                           WeightConverter=Converter, rename_source_key=rename_source_key)


def install(monkeypatch, rules=(), quantization_config=None):
    """Put modules called transformers into sys.modules: an AutoConfig that answers a config without a file, and the conversion
    functions with `rules`. Returns the config, which a test can change."""
    config = SimpleNamespace(quantization_config=quantization_config)
    lib = library(rules)
    top = types.ModuleType("transformers")
    top.AutoConfig = SimpleNamespace(from_pretrained=lambda folder: config)
    mapping = types.ModuleType("transformers.conversion_mapping")
    mapping.get_model_conversion_mapping = lib.get_model_conversion_mapping
    loading = types.ModuleType("transformers.core_model_loading")
    loading.WeightRenaming, loading.WeightConverter = Renaming, Converter
    loading.rename_source_key = rename_source_key
    monkeypatch.setitem(sys.modules, "transformers", top)
    monkeypatch.setitem(sys.modules, "transformers.conversion_mapping", mapping)
    monkeypatch.setitem(sys.modules, "transformers.core_model_loading", loading)
    return config
