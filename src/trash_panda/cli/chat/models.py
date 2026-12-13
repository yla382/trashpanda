"""The models in a folder: the Hugging Face cache, or a folder of model folders.

A model is a folder with a `config.json` and weights called `model*.safetensors` (one file, or shards). Pipelines of diffusers
(`model_index.json`, or a config with `_diffusers_version`) are not listed, since this is for language models. Three layouts are
read:

    <folder>/models--owner--name/snapshots/<revision>/...    the Hugging Face cache
    <folder>/name/...                                        a folder of model folders
    <folder>/owner/name/...                                  the same, one level deeper

It uses only the standard library, so it can be used without torch."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

_WEIGHTS = re.compile(r"model(?:\.(?P<v>[^.\-]+))?(?:-\d{5}-of-\d{5})?\.safetensors")    # the files that trash-panda reads


@dataclass(frozen=True)
class FoundModel:
    name: str          # "owner/name" for a cached repo, the folder's name otherwise
    path: Path         # the folder that holds config.json and the weights
    size: int          # bytes of the weights that would be read
    fits: Optional[bool] = None    # whether the model fits on the GPU (see fit.py); None when that is not known


def weight_files(folder: Path) -> List[Path]:
    """The weight files of the folder that a load would read: the plain ones, or those of one variant when there are no plain ones."""
    groups = {}
    try:
        names = sorted(p for p in folder.iterdir() if p.is_file())
    except OSError:
        return []
    for p in names:
        found = _WEIGHTS.fullmatch(p.name)
        if found:
            groups.setdefault(found.group("v"), []).append(p)
    if None in groups:
        return groups[None]
    return groups[sorted(groups)[0]] if groups else []


def is_text_model(folder: Path) -> bool:
    """A folder with a readable config.json (not a diffusers one) and weights that trash-panda reads."""
    config, pipeline = folder / "config.json", folder / "model_index.json"
    if not config.is_file() or pipeline.exists():
        return False
    try:
        if "_diffusers_version" in json.loads(config.read_text(encoding="utf-8")):
            return False
    except (OSError, ValueError, TypeError):
        return False
    return bool(weight_files(folder))


def _size(folder: Path) -> int:
    total = 0
    for p in weight_files(folder):
        try:
            total += p.stat().st_size                   # a link into the Hub cache's blobs is followed
        except OSError:
            pass
    return total


def _found(name: str, folder: Path) -> FoundModel:
    return FoundModel(name, folder, _size(folder))


def _snapshot(repo: Path) -> Optional[Path]:
    """The folder of the revision of a cached repo to use: the one `refs/main` names, else the newest that is a model."""
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = []
    try:
        ref = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
        if ref:
            candidates.append(snapshots / ref)
    except OSError:
        pass
    try:
        candidates += sorted((d for d in snapshots.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        pass
    return next((c for c in candidates if c.is_dir() and is_text_model(c)), None)


def _subfolders(folder: Path) -> List[Path]:
    try:
        return sorted((p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name.lower())
    except OSError:
        return []


def find_models(folder: Union[str, Path]) -> List[FoundModel]:
    """The models in `folder`, by name. A folder that is missing or cannot be read has none."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        return []
    if is_text_model(folder):
        return [_found(folder.name, folder)]
    found = []
    for entry in _subfolders(folder):
        if entry.name.startswith("models--"):
            snapshot = _snapshot(entry)
            if snapshot is not None:
                found.append(_found(entry.name[len("models--"):].replace("--", "/"), snapshot))
        elif entry.name.startswith(("datasets--", "spaces--")):
            continue
        elif is_text_model(entry):
            found.append(_found(entry.name, entry))
        else:
            found += [_found(f"{entry.name}/{sub.name}", sub) for sub in _subfolders(entry) if is_text_model(sub)]
    return sorted(found, key=lambda m: m.name.lower())


def display_name(path: Union[str, Path]) -> str:
    """The name to show for the folder of a model: `owner/name` for a snapshot of the Hugging Face cache, else the folder's name."""
    path = Path(path).expanduser()
    repo = path.parent.parent
    if path.parent.name == "snapshots" and repo.name.startswith("models--"):
        return repo.name[len("models--"):].replace("--", "/")
    return path.name


def fmt_size(n: int) -> str:
    """Bytes in decimal GB (or MB for a small model), as the plan shows them."""
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"
