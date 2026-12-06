"""Getting the folder of a pipeline: a folder on disk, or a repository of the Hugging Face Hub fetched into its cache.

    resolve_source("sd3-medium/")                         # a folder: used as it is
    resolve_source("stabilityai/stable-diffusion-3-...")  # a repo id: fetched, then the folder in the cache

Only the files that are needed are fetched (select_files()). A repo holds the same weights in several formats and variants,
and most of them are never read: the weights of a component are taken as safetensors, one variant of them, and the
single-file checkpoints at the top of a repo are left out. A component that has no safetensors keeps the files it has,
because diffusers loads those the normal way. The folder and the Hub are handled in trash_panda.common.hub."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from ..common.hub import _NEVER, _WEIGHT_SUFFIXES, _default_client, _HubClient, is_repo_id, resolve_folder  # noqa: F401
from ..common.weights import STEMS


def _safetensors_variant(name: str):
    """(True, the variant or None) for a safetensors weight file or the index json of safetensors shards, else (False, None)."""
    for stem in STEMS:
        s = re.escape(stem)
        for pattern in (rf"{s}\.(?P<v>[^.\-]+)(?:-\d{{5}}-of-\d{{5}})?\.safetensors",       # a variant, whole or a shard of it
                        rf"{s}\.safetensors\.index\.(?P<v>[^.]+)\.json",                     # the index of a sharded variant
                        rf"{s}(?:-\d{{5}}-of-\d{{5}})?\.safetensors",                        # plain, whole or a shard
                        rf"{s}\.safetensors\.index\.json"):                                  # the index of plain shards
            match = re.fullmatch(pattern, name)
            if match:
                return True, (match.groupdict().get("v") or None)
    if name.endswith(".safetensors") or re.fullmatch(r".+\.safetensors\.index(\.[^.]+)?\.json", name):
        return True, None                                                                     # another name: no variant
    return False, None


def _is_other_weight(name: str) -> bool:
    return name.endswith(_WEIGHT_SUFFIXES) or bool(re.fullmatch(r".+\.(bin|ckpt|pt|pth)\.index(\.[^.]+)?\.json", name))


def select_files(files: Sequence[str], variant: Optional[str] = None) -> List[str]:
    """The files of a repo that a pipeline needs, from the repo's list of file names.

    The small files all stay (configs, tokenizers, the scheduler) except pictures and notes. In each folder the
    safetensors weights of `variant` stay (the plain ones if the folder has no such variant, as diffusers does), with
    no other variant and no weights of another format. A folder with no safetensors keeps its other weights. Weights
    at the top of the repo are left out: the components are in the folders.

    Raises ValueError when a folder has only variants and none was asked for."""
    by_folder: Dict[str, List[str]] = defaultdict(list)
    for file in files:
        folder, _, name = file.rpartition("/")
        by_folder[folder].append(name)
    chosen: List[str] = []
    for folder, names in by_folder.items():
        def full(name):
            return f"{folder}/{name}" if folder else name

        safe = [(name, _safetensors_variant(name)[1]) for name in names if _safetensors_variant(name)[0]]
        others = [name for name in names if not _safetensors_variant(name)[0] and _is_other_weight(name)]
        plain = [name for name, v in safe if v is None]
        if folder == "":
            weights = set(name for name, _ in safe) | set(others)               # single-file checkpoints: not needed
        elif safe:
            if variant:
                use = [name for name, v in safe if v == variant] or plain
            else:
                use = plain
                if not plain:
                    raise ValueError(f"{folder}/ has only the variants {sorted({v for _, v in safe if v})} of its weights: "
                                     "say which with variant=")
            weights = set(name for name, _ in safe) | set(others)
            chosen.extend(full(name) for name in use)
        else:
            weights = set()                                                      # no safetensors: its other weights stay
        for name in names:
            if name in weights or name.startswith(".") or name.lower().endswith(_NEVER) or name.upper().startswith("LICENSE"):
                continue
            chosen.append(full(name))
    return sorted(set(chosen))


def resolve_source(source: Union[str, Path], *, hub: Optional[bool] = None, variant: Optional[str] = None,
                   revision: Optional[str] = None, token: Optional[str] = None, cache_dir: Union[None, str, Path] = None,
                   local_files_only: bool = False, client=None) -> Path:
    """The folder of the pipeline `source` names: `source` itself when it is a folder, else the repo of that name fetched
    into the Hub cache (see trash_panda.common.hub.resolve_folder() for the arguments). The files that are fetched are
    those of select_files(). `client` is what talks to the Hub, for tests."""
    return resolve_folder(source, select_files, hub=hub, variant=variant, revision=revision, token=token,
                          cache_dir=cache_dir, local_files_only=local_files_only, client=client,
                          make_client=lambda: _default_client())          # looked up here, so a test can replace it
