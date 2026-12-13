"""`trash-panda chat`: a chat session with a language model. For now it goes as far as choosing the model: the banner, the folder
the models are in, and the list to choose from."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.text import Text

from ... import __version__
from . import settings
from .banner import DIM, banner_lines
from .models import find_models
from .picker import choose

console = Console()


def _ask_folder() -> None:
    """The `e` key: a new default folder, or `cache` for the Hugging Face cache again. An empty answer changes nothing."""
    answer = typer.prompt("Folder with your models (cache = Hugging Face cache, empty = keep)", default="",
                          show_default=False).strip()
    if not answer:
        return
    if answer.lower() == "cache":
        settings.save_model_dir(None)
        return
    folder = Path(answer).expanduser()
    if not folder.is_dir():
        console.print(f"{settings.shorten(folder)} is not a folder; nothing changed.", style="yellow", markup=False)
        return
    settings.save_model_dir(folder)


def pick_model(models_dir: Optional[str] = None) -> Optional[str]:
    """Show the folder and its models until one is chosen. Returns the folder of the model, what was typed under "Other", or
    None when the person quits."""
    while True:
        folder = settings.model_dir(models_dir)
        models = find_models(folder)
        line = Text("Models in ", style=DIM)
        line.append(settings.shorten(folder), style="bold")
        if settings.is_hf_cache(folder):
            line.append(" (Hugging Face cache)", style=DIM)
        console.print(line)
        if not models:
            console.print("No models found in this folder.", style="yellow", markup=False)
        choice = choose(models, console.width)
        if choice.kind == "quit":
            return None
        if choice.kind == "folder":
            _ask_folder()
            models_dir = None                      # a folder that was just chosen replaces --models-dir
            continue
        if choice.kind == "other":
            return typer.prompt("Hub repo id or folder").strip()
        return str(choice.model.path)


def chat_command(
    model: Optional[str] = typer.Argument(None, help="A folder, or a Hugging Face repo id. Without it, you choose from the models in your folder."),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="The folder to look for models in, for this run (the default is saved with the e key)."),
) -> None:
    """Chat with a language model. This first version stops after the model is chosen."""
    console.print()
    for line in banner_lines(console.width, __version__):
        console.print(line)
    console.print()
    chosen = model if model else pick_model(models_dir)
    if not chosen:
        raise typer.Exit()
    console.print(f"Chosen: {chosen}", markup=False, soft_wrap=True)
    console.print("Loading the model and the chat are not built yet.", style=DIM, markup=False)
