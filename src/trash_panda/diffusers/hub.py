"""Getting the folder of a pipeline: a folder on disk, or a repository of the Hugging Face Hub fetched into its cache.

    resolve_source("sd3-medium/")                         # a folder: used as it is
    resolve_source("stabilityai/stable-diffusion-3-...")  # a repo id: fetched, then the folder in the cache

Only the files that are needed are fetched. A repo holds the same weights in several formats and variants, and most of
them are never read: the weights of a component are taken as safetensors, one variant of them, and the single-file
checkpoints at the top of a repo are left out. A component that has no safetensors keeps the files it has, because
diffusers loads those the normal way. `huggingface_hub` is imported when a repo is fetched, not before."""

from __future__ import annotations

import glob
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .weights import STEMS

_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.\-]*/[A-Za-z0-9][\w.\-]*$", re.ASCII)       # owner/name: letters, digits, _ - .
_WEIGHT_SUFFIXES = (".bin", ".ckpt", ".pt", ".pth", ".onnx", ".onnx_data", ".msgpack", ".h5", ".gguf", ".pb", ".tflite", ".ot")
_NEVER = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4")          # never needed to run a pipeline


def is_repo_id(text: str) -> bool:
    """True for the form of a Hub repo id: `owner/name`."""
    return bool(_REPO_ID.match(str(text)))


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


class _HubClient:
    """What is asked of the Hub: the names of the files of a repo, and a download of some of them."""

    def list_files(self, repo_id: str, revision: Optional[str], token: Optional[str]) -> List[str]:
        from huggingface_hub import HfApi

        return list(HfApi(token=token).list_repo_files(repo_id, revision=revision))

    def download(self, repo_id: str, files: Optional[Sequence[str]], revision: Optional[str], token: Optional[str],
                 cache_dir: Union[None, str, Path], local_files_only: bool) -> str:
        from huggingface_hub import snapshot_download

        patterns = None if files is None else [glob.escape(file) for file in files]
        return snapshot_download(repo_id, revision=revision, token=token, cache_dir=cache_dir, allow_patterns=patterns,
                                 local_files_only=local_files_only)


def _default_client() -> _HubClient:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        raise ImportError("fetching a pipeline from the Hugging Face Hub needs huggingface_hub: "
                          "pip install huggingface_hub (or give a folder on disk)") from None
    return _HubClient()


def resolve_source(source: Union[str, Path], *, hub: Optional[bool] = None, variant: Optional[str] = None,
                   revision: Optional[str] = None, token: Optional[str] = None, cache_dir: Union[None, str, Path] = None,
                   local_files_only: bool = False, client=None) -> Path:
    """The folder of the pipeline `source` names: `source` itself when it is a folder, else the repo of that name fetched
    into the Hub cache.

    hub  None decides by looking: an existing folder is used, and what has the form `owner/name` is a repo id. True is a
         repo id even if a folder of that name exists; False is a folder and nothing else.
    variant        picks which weights are fetched (see select_files())
    revision, token, cache_dir   as for the Hub: a branch or commit, a login token (default: the one that is logged in
                   or in HF_TOKEN) for gated models, and where the cache is (default: the Hub's)
    local_files_only   do not go online: the snapshot that is in the cache already, whole
    client         what talks to the Hub, for tests"""
    path = Path(source)
    if hub is False or (hub is None and path.is_dir()):
        if not path.is_dir():
            raise ValueError(f"{source} is not a folder (hub=False was given)")
        return path
    if not is_repo_id(str(source)):
        what = "a repo id of the form owner/name" if hub else "a folder or a repo id of the form owner/name"
        raise ValueError(f"{source!r} is not {what}")
    repo_id = str(source)
    client = client or _default_client()
    try:
        if local_files_only:
            files = None
        else:
            files = select_files(client.list_files(repo_id, revision, token), variant)
            print(f"trash-panda: fetching {len(files)} files of {repo_id} (the ones in the cache are not fetched again)")
        return Path(client.download(repo_id, files, revision, token, cache_dir, local_files_only))
    except ValueError:
        raise
    except Exception as err:
        raise OSError(f"could not get {repo_id} from the Hugging Face Hub: {err}. If it is a folder on disk, check the "
                      "path or pass hub=False") from err
