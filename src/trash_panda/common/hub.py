"""Getting the folder of a model: a folder on disk, or a repository of the Hugging Face Hub fetched into its cache.

    resolve_folder("sd3-medium/", select)                 # a folder: used as it is
    resolve_folder("owner/name", select)                  # a repo id: the files that `select` picks are fetched

A repo holds the same weights in several formats and variants, and most of them are never read, so what is fetched is chosen
by a function that knows the kind of repo (a diffusers pipeline, a transformers model): see trash_panda.diffusers.hub and
trash_panda.transformers.source. `huggingface_hub` is imported when a repo is fetched, not before."""

from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.\-]*/[A-Za-z0-9][\w.\-]*$", re.ASCII)       # owner/name: letters, digits, _ - .
_WEIGHT_SUFFIXES = (".bin", ".ckpt", ".pt", ".pth", ".onnx", ".onnx_data", ".msgpack", ".h5", ".gguf", ".pb", ".tflite", ".ot")
_NEVER = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4")          # never needed to run a model


def is_repo_id(text: str) -> bool:
    """True for the form of a Hub repo id: `owner/name`."""
    return bool(_REPO_ID.match(str(text)))


class _HubClient:
    """What is asked of the Hub: the names of the files of a repo, and a download of some of them."""

    def list_files(self, repo_id: str, revision: Optional[str], token: Optional[str]) -> List[str]:
        from huggingface_hub import HfApi

        return list(HfApi(token=token).list_repo_files(repo_id, revision=revision))

    def cached_files(self, repo_id: str, revision: Optional[str], cache_dir: Union[None, str, Path]) -> Optional[List[str]]:
        """The names of the files of a repo as the cache has them from an earlier fetch, or None when the cache has no list
        (a cache of an older huggingface_hub, or a repo that was never fetched)."""
        try:
            from huggingface_hub import get_cached_repo_tree
        except ImportError:
            return None
        try:
            return [entry.path for entry in get_cached_repo_tree(repo_id, revision=revision, cache_dir=cache_dir)]
        except Exception:        # noqa: BLE001 - no cached list is not an error: the snapshot is looked at as it is
            return None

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


def resolve_folder(source: Union[str, Path], select: Callable[[Sequence[str], Optional[str]], List[str]], *,
                   hub: Optional[bool] = None, variant: Optional[str] = None, revision: Optional[str] = None,
                   token: Optional[str] = None, cache_dir: Union[None, str, Path] = None, local_files_only: bool = False,
                   client=None, make_client: Optional[Callable[[], object]] = None) -> Path:
    """The folder that `source` names: `source` itself when it is a folder, else the repo of that name fetched into the Hub
    cache. `select(files, variant)` gives the files of the repo that are needed, from the repo's list of file names.

    hub  None decides by looking: an existing folder is used, and what has the form `owner/name` is a repo id. True is a
         repo id even if a folder of that name exists; False is a folder and nothing else.
    variant        passed to `select`, which picks which weights are fetched
    revision, token, cache_dir   as for the Hub: a branch or commit, a login token (default: the one that is logged in
                   or in HF_TOKEN) for gated models, and where the cache is (default: the Hub's)
    local_files_only   do not go online: the snapshot that is in the cache already. It has to hold the files that `select`
                   picks from the repo's file list in the cache (the list of an earlier fetch); without that list, whatever
                   the snapshot holds
    client         what talks to the Hub, for tests; `make_client` makes one when it is needed and none is given (default:
                   one that uses huggingface_hub)"""
    path = Path(source)
    if hub is False or (hub is None and path.is_dir()):
        if not path.is_dir():
            raise ValueError(f"{source} is not a folder (hub=False was given)")
        return path
    if not is_repo_id(str(source)):
        what = "a repo id of the form owner/name" if hub else "a folder or a repo id of the form owner/name"
        raise ValueError(f"{source!r} is not {what}")
    repo_id = str(source)
    client = client or (make_client or _default_client)()
    try:
        if local_files_only:
            # The cache remembers the file list of the whole repo, and a snapshot is complete when it holds the files asked
            # for: only the files that `select` picks are asked for, as when they were fetched (README.md and the like were
            # never fetched). With no list in the cache, the snapshot is taken as it is.
            cached = getattr(client, "cached_files", lambda *args: None)(repo_id, revision, cache_dir)
            files = None if cached is None else select(cached, variant)
        else:
            files = select(client.list_files(repo_id, revision, token), variant)
            print(f"trash-panda: fetching {len(files)} files of {repo_id} (the ones in the cache are not fetched again)")
        return Path(client.download(repo_id, files, revision, token, cache_dir, local_files_only))
    except ValueError:
        raise
    except Exception as err:
        raise OSError(f"could not get {repo_id} from the Hugging Face Hub: {err}. If it is a folder on disk, check the "
                      "path or pass hub=False") from err
