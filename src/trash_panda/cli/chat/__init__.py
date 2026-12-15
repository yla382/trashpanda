"""`trash-panda chat`: a chat session with a language model. For now it goes as far as choosing the model: the banner, the folder
the models are in, and the list to choose from."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.text import Text

from ... import __version__
from ...common.hub import is_repo_id
from . import settings
from .fit import free_vram, mark_fit, streams_in_bf16
from .banner import DIM, banner_lines
from .branches import MAX_BRANCHES, stream_branches
from .models import display_name, find_models, is_text_model
from .load import describe, find_or_fetch, load_model, require_libraries
from .picker import choose
from .session import header, read_prompt, run_session, stream_reply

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


def pick_model(models_dir: Optional[str] = None, max_context: int = 4096) -> Optional[str]:
    """Show the folder and its models until one is chosen. Returns the folder of the model, a Hub repo id typed under "Other", or
    None when the person quits. A folder typed under "Other" is listed in its place for the rest of the run; the saved default
    changes only when the person answers yes to "Use ... as your default folder from now on?"."""
    while True:
        folder = settings.model_dir(models_dir)
        models = mark_fit(find_models(folder), free_vram(), max_context)
        line = Text("Models in ", style=DIM)
        line.append(settings.shorten(folder), style="bold")
        if settings.is_hf_cache(folder):
            line.append(" (Hugging Face cache)", style=DIM)
        elif models_dir is not None:
            line.append(" (this run only)", style=DIM)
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
            typed = typer.prompt("Hub repo id or folder (empty = back)", default="", show_default=False).strip()
            if not typed:
                continue
            path = Path(typed).expanduser()
            if path.is_dir():
                if is_text_model(path):            # the folder is a model itself
                    return str(path)
                models_dir = str(path)             # list the models in it
                if find_models(path) and path.absolute() != settings.model_dir().absolute() and typer.confirm(
                        f"Use {settings.shorten(path)} as your default folder from now on?", default=False):
                    settings.save_model_dir(path)
                    models_dir = None              # it is the saved default now, not only for this run
                    console.print("Saved. `e` changes it; typing cache there puts the Hugging Face cache back.", style=DIM, markup=False)
                continue
            if is_repo_id(typed):
                return typed
            console.print(f"{typed} is not a folder or a Hub repo id (owner/name).", style="yellow", markup=False)
            continue
        return str(choice.model.path)


def chat_command(
    model: Optional[str] = typer.Argument(None, help="A folder, or a Hugging Face repo id. Without it, you choose from the models in your folder."),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="The folder to look for models in, for this run (the default is saved with the e key)."),
    max_context: int = typer.Option(4096, "--max-context", min=64, help="The longest message and reply together, in tokens. The VRAM for its cache is kept free."),
    max_new_tokens: int = typer.Option(512, "--max-new-tokens", min=1, help="The longest reply, in tokens."),
    max_vram: Optional[str] = typer.Option(None, "--max-vram", help='VRAM the model may use, for example "6GB" (default: what is free).'),
    branches: int = typer.Option(0, "--branches", min=0, max=MAX_BRANCHES, help="Write answers that split into parts as up to this many sections at the same time (2 to 8; 0 = off). The context is shared between them. Start a message with /seq to answer it as one piece."),
    fp8: Optional[bool] = typer.Option(None, "--fp8/--no-fp8", help="Store the weights as fp8: half the size of bf16, faster when the model does not fit on the GPU, a small loss of accuracy. Default: only when the model would not fit in its own dtype."),
) -> None:
    """Chat with a language model. Each message is answered on its own, with no memory of the earlier ones."""
    require_libraries()
    console.print()
    for line in banner_lines(console.width, __version__):
        console.print(line)
    console.print()
    chosen = model if model else pick_model(models_dir, max_context)
    if not chosen:
        raise typer.Exit()
    try:
        folder = find_or_fetch(chosen, lambda question: typer.confirm(question, default=False))
    except (ValueError, OSError) as err:
        console.print(str(err), style="red", markup=False)
        raise typer.Exit(1)
    if folder is None:
        console.print("Nothing downloaded.", style=DIM, markup=False)
        raise typer.Exit()

    parts = branches if branches >= 2 else 0                                    # one branch is no branches
    if parts and max_context // parts < 128:
        console.print(f"--max-context {max_context} is too small for {parts} parts (each gets {max_context // parts} tokens); "
                      "use a larger --max-context or fewer --branches.", style="red", markup=False)
        raise typer.Exit(1)
    if parts:
        max_context = (max_context // parts) * parts                            # what the caches of the parts add up to
    use_fp8 = fp8 if fp8 is not None else bool(streams_in_bf16(folder, max_context))
    try:
        with console.status(f"loading {chosen}{' as fp8' if use_fp8 else ''} ...", spinner="dots"):
            model, tokenizer = load_model(folder, max_context // parts if parts else max_context, max_vram, fp8=use_fp8,
                                          max_batch=parts or 1)
    except (ValueError, NotImplementedError, OSError) as err:       # names that do not pair, a format that is not read, ...
        console.print(f"Could not load {chosen}: {err}", style="red", markup=False)
        raise typer.Exit(1)
    name = display_name(folder) if Path(chosen).expanduser().is_dir() else chosen
    console.print(header(describe(model, name, max_context)))
    if parts:
        console.print(f"Parts in parallel: up to {parts} sections per answer. Start a message with /seq to answer it as one piece.",
                      style=DIM, markup=False)

    def one_piece(text: str):
        return stream_reply(model, tokenizer, text, max_context, max_new_tokens, console)

    def answer(text: str):
        if text.lower().startswith("/seq"):
            text = text[4:].strip()
            if not text:
                console.print("Usage: /seq <message>", style=DIM, markup=False)
                return None
            return one_piece(text)
        return stream_branches(model, tokenizer, text, parts, max_context, max_new_tokens, console, one_piece) if parts else one_piece(text)

    try:
        run_session(console, lambda: read_prompt(console), answer)
    finally:
        model.trash_panda.release()
