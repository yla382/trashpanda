"""Getting the folder of a transformers model: a folder on disk, or a repository of the Hugging Face Hub fetched into its cache.

Only the files that are needed are fetched: the configs, the tokenizer files and the safetensors weights of one variant. A
repo often holds the same weights in several formats, and the ones that are not read (`.bin`, `.gguf`, `.onnx`...) are left
out. `huggingface_hub` is imported when a repo is fetched, not before."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence, Union

from ..common.hub import _NEVER, _WEIGHT_SUFFIXES, resolve_folder

_WHOLE = re.compile(r"model(?:\.(?P<v>[^.\-]+))?(?:-\d{5}-of-\d{5})?\.safetensors")
_INDEX = re.compile(r"model\.safetensors\.index(?:\.(?P<v>[^.]+))?\.json")


def select_model_files(files: Sequence[str], variant: Optional[str] = None) -> List[str]:
    """The files of a repo that a model needs, from the repo's list of file names.

    The small files stay (configs, tokenizers, templates) except pictures and notes. Of the weights only the safetensors
    called `model` stay (whole, or shards with their index): those of `variant`, or the plain ones when the repo has no such
    variant. Weights in another format, and safetensors under another name or in a folder, are left out.

    Raises ValueError when the repo has only variants of its weights and none was asked for."""
    weights = {}
    chosen: List[str] = []
    for file in files:
        folder, _, name = file.rpartition("/")
        match = None if folder else (_WHOLE.fullmatch(name) or _INDEX.fullmatch(name))
        if match:
            weights[file] = match.group("v")
            continue
        is_weight = name.endswith(_WEIGHT_SUFFIXES + (".safetensors",)) or ".safetensors.index" in name \
            or bool(re.fullmatch(r".+\.(bin|ckpt|pt|pth)\.index(\.[^.]+)?\.json", name))
        if is_weight or name.startswith(".") or name.lower().endswith(_NEVER) or name.upper().startswith("LICENSE"):
            continue
        chosen.append(file)
    plain = [f for f, v in weights.items() if v is None]
    if variant:
        use = [f for f, v in weights.items() if v == variant] or plain
    else:
        use = plain
        if weights and not plain:
            raise ValueError(f"the repo has only the variants {sorted({v for v in weights.values() if v})} of its weights: "
                             "say which with variant=")
    return sorted(set(chosen) | set(use))


def resolve_model_source(source: Union[str, Path], *, hub: Optional[bool] = None, variant: Optional[str] = None,
                         revision: Optional[str] = None, token: Optional[str] = None,
                         cache_dir: Union[None, str, Path] = None, local_files_only: bool = False, client=None) -> Path:
    """The folder of the model `source` names: `source` itself when it is a folder, else the repo of that name fetched into
    the Hub cache, the files of select_model_files() only. The arguments are those of resolve_folder()
    (see trash_panda.common.hub)."""
    return resolve_folder(source, select_model_files, hub=hub, variant=variant, revision=revision, token=token,
                          cache_dir=cache_dir, local_files_only=local_files_only, client=client)
