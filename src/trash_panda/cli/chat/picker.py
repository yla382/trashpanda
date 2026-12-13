"""The screen that chooses a model: a boxed list of the models in the folder, with "Other" under them.

    ╭──────────────────────────────────────────────────────╮
    │ ❯ Qwen/Qwen3-8B             16.4 GB  streams         │
    │   Qwen/Qwen2.5-3B-Instruct   6.2 GB  fits on the GPU │
    │   Other: a Hub repo id or a folder ...               │
    ╰──────────────────────────────────────────────────────╯
    ↑↓ move · enter choose · e change folder · ctrl-x quit

In a terminal the keys work (prompt_toolkit); without one (a pipe, a test) the same choices are asked as numbers."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import typer

from .banner import CLAY, DIM
from .models import FoundModel, fmt_size

OTHER = "Other: a Hub repo id or a folder ..."
HINT = "↑↓ move · enter choose · e change folder · ctrl-x quit"


@dataclass(frozen=True)
class Choice:
    kind: str                              # "model", "other", "folder" (change the folder) or "quit"
    model: Optional[FoundModel] = None


def _fit_text(model: FoundModel) -> str:
    return "" if model.fits is None else ("fits on the GPU" if model.fits else "streams")


def _fit_style(model: FoundModel) -> str:
    return "class:ok" if model.fits else "class:warn"


def _fit(text: str, room: int) -> str:
    return text if len(text) <= room else text[: max(room - 1, 0)] + "…"


def render(models: List[FoundModel], index: int, width: int) -> List[Tuple[str, str]]:
    """The picker as (style, text) pieces for prompt_toolkit, a box `width` columns wide with row `index` marked."""
    inner = width - 4                                              # between "│ " and " │"
    sizes = [fmt_size(m.size) for m in models]
    size_w = max((len(s) for s in sizes), default=0)
    fit_w = max((len(_fit_text(m)) for m in models), default=0)
    name_w = inner - 2 - (size_w + 2 if size_w else 0) - (fit_w + 2 if fit_w else 0)             # the marker takes 2 columns
    out: List[Tuple[str, str]] = [("class:border", "╭" + "─" * (width - 2) + "╮\n")]
    for i in range(len(models) + 1):
        chosen = i == index
        out.append(("class:border", "│ "))
        out.append(("class:clay", "❯ ") if chosen else ("", "  "))
        if i < len(models):
            name = _fit(models[i].name, name_w)
            out.append(("class:sel" if chosen else "class:name", name.ljust(name_w)))
            out.append(("class:dim", "  " + sizes[i].rjust(size_w)))
            if fit_w:
                out.append((_fit_style(models[i]), "  " + _fit_text(models[i]).ljust(fit_w)))
        else:
            out.append(("class:sel" if chosen else "class:dim", _fit(OTHER, inner - 2).ljust(inner - 2)))
        out.append(("class:border", " │\n"))
    out.append(("class:border", "╰" + "─" * (width - 2) + "╯\n"))
    out.append(("class:dim", " " + HINT + "\n"))
    return out


def _with_keys(models: List[FoundModel], width: int) -> Choice:
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style

    index = [0]
    last = len(models)                                             # the "Other" row

    keys = KeyBindings()

    @keys.add("up")
    @keys.add("k")
    def _up(event):
        index[0] = max(index[0] - 1, 0)

    @keys.add("down")
    @keys.add("j")
    def _down(event):
        index[0] = min(index[0] + 1, last)

    @keys.add("enter")
    def _choose(event):
        event.app.exit(result=Choice("model", models[index[0]]) if index[0] < last else Choice("other"))

    @keys.add("e")
    def _folder(event):
        event.app.exit(result=Choice("folder"))

    @keys.add("c-x")                      # the key that is shown: ctrl-c is "copy" in many terminals
    @keys.add("c-c")
    @keys.add("c-d")
    @keys.add("q")
    def _quit(event):
        event.app.exit(result=Choice("quit"))

    style = Style.from_dict({"clay": CLAY, "border": "#3a3c42", "dim": DIM, "name": "#d8d8d4", "sel": "bg:#2a2320 #f2f2ee",
                             "ok": "#7fb685", "warn": "#d9a441"})
    control = FormattedTextControl(lambda: render(models, index[0], width), show_cursor=False)
    app = Application(layout=Layout(Window(control, dont_extend_height=True)), key_bindings=keys, style=style,
                      full_screen=False, erase_when_done=False)
    return app.run()


def _plain(models: List[FoundModel]) -> Choice:
    """The same choices without a terminal: a number, `o` for Other, `e` to change the folder, `q` to quit."""
    for i, m in enumerate(models, 1):
        typer.echo(f"  {i}) {m.name}  {fmt_size(m.size)}" + (f"  {_fit_text(m)}" if m.fits is not None else ""))
    typer.echo("  o) Other: a Hub repo id or a folder")
    typer.echo("  e) change the folder")
    while True:
        answer = typer.prompt("Choose", default="", show_default=False).strip().lower()
        if answer in ("q", "quit"):
            return Choice("quit")
        if answer == "o":
            return Choice("other")
        if answer == "e":
            return Choice("folder")
        if answer.isdigit() and 1 <= int(answer) <= len(models):
            return Choice("model", models[int(answer) - 1])
        typer.echo("Type a number, o, e or q.")


def choose(models: List[FoundModel], width: int) -> Choice:
    """Ask for a model: with the keys in a terminal, with numbers otherwise."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            import prompt_toolkit  # noqa: F401
        except ImportError:
            raise SystemExit("The chat screen needs prompt_toolkit: pip install 'dumpsterpanda[chat]'")
        return _with_keys(models, min(max(width, 40), 72))
    return _plain(models)
