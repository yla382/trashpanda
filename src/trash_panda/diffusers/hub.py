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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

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
        if folder == "":
            weights = {name for name in names if _safetensors_variant(name)[0] or _is_other_weight(name)}   # single-file checkpoints: not needed
            chosen.extend(name for name in names if name not in weights and not _is_skipped(name))
        else:
            chosen.extend(f"{folder}/{name}" for name in _select_in_folder(names, variant, f"{folder}/"))
    return sorted(set(chosen))


def _is_skipped(name: str) -> bool:
    return name.startswith(".") or name.lower().endswith(_NEVER) or name.upper().startswith("LICENSE")


def _select_in_folder(names: Sequence[str], variant: Optional[str], label: str) -> List[str]:
    """The files of one model folder that are needed, from the names in it: its small files, and the safetensors weights of
    `variant` (the plain ones if there is no such variant). `label` says which folder in the error."""
    safe = [(name, _safetensors_variant(name)[1]) for name in names if _safetensors_variant(name)[0]]
    others = [name for name in names if not _safetensors_variant(name)[0] and _is_other_weight(name)]
    plain = [name for name, v in safe if v is None]
    chosen: List[str] = []
    if safe:
        if variant:
            use = [name for name, v in safe if v == variant] or plain
        else:
            use = plain
            if not plain:
                raise ValueError(f"{label} has only the variants {sorted({v for _, v in safe if v})} of its weights: "
                                 "say which with variant=")
        weights = set(name for name, _ in safe) | set(others)
        chosen.extend(use)
    else:
        weights = set()                                                          # no safetensors: its other weights stay
    chosen.extend(name for name in names if name not in weights and not _is_skipped(name))
    return chosen


def select_model_files(files: Sequence[str], variant: Optional[str] = None) -> List[str]:
    """The files of a repo that holds one model (a ControlNet: `config.json` and the weights at the top of the repo) that are
    needed, from the repo's list of file names. The files at the top are chosen as select_files() chooses those of a
    component folder; what is in folders of the repo (pictures, other formats) is left out.

    Raises ValueError when the repo has only variants of its weights and none was asked for."""
    return sorted(set(_select_in_folder([f for f in files if "/" not in f], variant, "the repo")))


def resolve_source(source: Union[str, Path], *, hub: Optional[bool] = None, variant: Optional[str] = None,
                   revision: Optional[str] = None, token: Optional[str] = None, cache_dir: Union[None, str, Path] = None,
                   local_files_only: bool = False, client=None) -> Path:
    """The folder of the pipeline `source` names: `source` itself when it is a folder, else the repo of that name fetched
    into the Hub cache (see trash_panda.common.hub.resolve_folder() for the arguments). The files that are fetched are
    those of select_files(). `client` is what talks to the Hub, for tests."""
    return resolve_folder(source, select_files, hub=hub, variant=variant, revision=revision, token=token,
                          cache_dir=cache_dir, local_files_only=local_files_only, client=client,
                          make_client=lambda: _default_client())          # looked up here, so a test can replace it


def resolve_model(source: Union[str, Path], *, hub: Optional[bool] = None, variant: Optional[str] = None,
                  revision: Optional[str] = None, token: Optional[str] = None, cache_dir: Union[None, str, Path] = None,
                  local_files_only: bool = False, client=None) -> Path:
    """The folder of the single model `source` names (a ControlNet): `source` itself when it is a folder, else the repo of that
    name fetched into the Hub cache, the files of select_model_files() only. The arguments are those of resolve_source()."""
    return resolve_folder(source, select_model_files, hub=hub, variant=variant, revision=revision, token=token,
                          cache_dir=cache_dir, local_files_only=local_files_only, client=client,
                          make_client=lambda: _default_client())

_STAGED_KEYS = ("source", "revision", "hub", "token", "cache_dir", "local_files_only")


def _resolve_staged_entry(name: str, entry: Any, *, variant, token, cache_dir, local_files_only, client) -> Path:
    if isinstance(entry, Mapping):
        unknown = [key for key in entry if key not in _STAGED_KEYS]
        if unknown:
            raise ValueError(f"staged {name!r}: {unknown} are not keys of a staged model; the keys are {list(_STAGED_KEYS)}")
        if "source" not in entry:
            raise ValueError(f"staged {name!r}: a mapping needs a 'source' (a folder or a repo id)")
        arguments = dict(entry)
        source = arguments.pop("source")
    else:
        source, arguments = entry, {}
    arguments.setdefault("token", token)
    arguments.setdefault("cache_dir", cache_dir)
    arguments.setdefault("local_files_only", local_files_only)
    try:
        return resolve_model(source, variant=variant, client=client, **arguments)
    except (ValueError, OSError) as err:
        raise type(err)(f"staged {name!r}: {err}") from err


def resolve_staged(staged: Optional[Mapping[str, Any]], *, variant: Optional[str] = None, token: Optional[str] = None,
                   cache_dir: Union[None, str, Path] = None, local_files_only: bool = False, client=None):
    """The folders of the models of `staged={name: model or [models]}`, in the same shape. A model is a folder, a repo id
    (fetched into the Hub cache), or a mapping that says more: `{"source": "owner/name", "revision": "refs/pr/3", "hub": True}`
    (the keys: source, revision, hub, token, cache_dir, local_files_only). A key that a mapping leaves out is taken from the
    arguments here, except `revision` and `hub`, which are the pipeline's own and mean nothing for another repo (None:
    the default branch, and a folder that exists wins over a repo id). `variant` is the one of the pipeline."""
    shared = dict(variant=variant, token=token, cache_dir=cache_dir, local_files_only=local_files_only, client=client)
    resolved: Dict[str, Any] = {}
    for name, entry in (staged or {}).items():
        if isinstance(entry, (list, tuple)):
            resolved[name] = [_resolve_staged_entry(f"{name}_{i}", item, **shared) for i, item in enumerate(entry)]
        else:
            resolved[name] = _resolve_staged_entry(name, entry, **shared)
    return resolved
