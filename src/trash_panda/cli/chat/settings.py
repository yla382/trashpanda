"""The folder that `trash-panda chat` looks for models in: one default, the Hugging Face cache until it is changed.

    --models-dir PATH          for one run (highest)
    TRASH_PANDA_MODEL_DIR      from the environment
    <TRASH_PANDA_HOME>/profile.json   the key model_dir, saved by the `e` key of the picker
    the Hugging Face cache     when nothing else is set

It uses only the standard library, so it can be used without torch."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Union

from ... import paths

ENV = "TRASH_PANDA_MODEL_DIR"
FILE = "profile.json"
KEY = "model_dir"


def hf_cache_dir() -> Path:
    """The folder of the Hugging Face Hub cache, where the Hub library keeps the models it downloaded."""
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        chosen = os.environ.get(var, "").strip()
        if chosen:
            return Path(chosen).expanduser()
    home = os.environ.get("HF_HOME", "").strip()
    if home:
        return Path(home).expanduser() / "hub"
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(base).expanduser() if base else Path.home() / ".cache") / "huggingface" / "hub"


def settings_file() -> Path:
    return paths.cache_dir() / FILE


def load_profile() -> dict:
    """The whole profile, or {} when the file is missing, cannot be read or is not a JSON object."""
    try:
        data = json.loads(settings_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_profile(profile: dict) -> None:
    path = settings_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=1), encoding="utf-8")


def saved_model_dir() -> Optional[Path]:
    """The folder that was saved, or None when there is none or the file cannot be read."""
    value = load_profile().get(KEY)
    return Path(value).expanduser() if isinstance(value, str) and value.strip() else None


def model_dir(override: Union[None, str, Path] = None) -> Path:
    """The folder to look for models in: `override`, else the environment, else the saved one, else the Hugging Face cache."""
    if override is not None and str(override).strip():
        return Path(override).expanduser()
    chosen = os.environ.get(ENV, "").strip()
    if chosen:
        return Path(chosen).expanduser()
    return saved_model_dir() or hf_cache_dir()


def save_model_dir(folder: Union[None, str, Path]) -> None:
    """Keep `folder` as the default for the next runs. None, or the Hugging Face cache itself, removes the key so the cache is
    used; the other keys of the profile stay."""
    profile = load_profile()
    if folder is None or is_hf_cache(folder):
        profile.pop(KEY, None)
    else:
        profile[KEY] = str(Path(folder).expanduser().absolute())
    save_profile(profile)


def is_hf_cache(folder: Union[str, Path]) -> bool:
    return Path(folder).expanduser().absolute() == hf_cache_dir().absolute()


def shorten(folder: Union[str, Path]) -> str:
    """The folder with the home folder written as ~."""
    text, home = str(Path(folder).expanduser()), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text
