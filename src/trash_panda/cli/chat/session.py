"""The chat itself: what is sent to the model, how a reply is streamed, and the loop that reads one prompt after another.

Each prompt is a conversation of its own (there is no history yet). The prompt goes through the chat template of the model
when it has one."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.live import Live
from rich.markdown import Markdown
from rich.box import ROUNDED
from rich.padding import Padding
from rich.segment import Segment
from rich.panel import Panel
from rich.text import Text

from .banner import CLAY, DIM
from .models import fmt_size

HELP = "Type a message and press enter. /exit leaves, /help shows this. Ctrl-C stops a reply."
EXIT = ("/exit", "/quit", "/bye")


class Tail:
    """Shows `inner`, or only its last lines when it is taller than the terminal.

    A live area that is taller than the window cannot be repainted: the lines that have scrolled off cannot be reached, so each
    refresh prints the top of the reply again. While a reply streams, this shows the part that fits; the whole reply is printed
    once when it is finished."""

    def __init__(self, inner, spare: int = 1):
        self.inner, self.spare = inner, spare

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        room = max(3, console.size.height - self.spare)
        lines = console.render_lines(self.inner, options.update(height=None), pad=False)
        for number, line in enumerate(lines[-room:]):
            if number:
                yield Segment.line()
            yield from line


@dataclass(frozen=True)
class Reply:
    tokens: int
    seconds: float
    stopped: bool = False
    parts: int = 0                                                # the sections that were written in parallel (0: one piece)


def build_prompt(tokenizer, text: str):
    """(the text to tokenize, whether the tokenizer should add its special tokens) for one user message."""
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        return prompt, False                                      # the template has put the special tokens in
    return text, True


def token_budget(prompt_tokens: int, max_context: int, max_new_tokens: int) -> int:
    """How many tokens a reply may have so that the prompt and the reply fit in `max_context`; 0 or less when the prompt does not."""
    return min(max_new_tokens, max_context - prompt_tokens)


def stats_line(reply: Reply) -> str:
    rate = f" · {reply.tokens / reply.seconds:.1f} tok/s" if reply.seconds > 0 and reply.tokens > 1 else ""
    seconds = f"{reply.seconds:.1f}" if reply.seconds < 10 else f"{reply.seconds:.0f}"
    parts = f" · {reply.parts} parts in parallel" if reply.parts else ""
    return f"{reply.tokens} tokens{rate} · {seconds} s{parts}" + (" · stopped" if reply.stopped else "")


def header(info) -> Text:
    """The card under the banner: model, dtype, context, the GPU, and the weights on it and streamed to it."""
    text = Text()
    text.append(info.name, style="bold")
    text.append(f"  ·  {info.dtype}", style=DIM)
    if getattr(info, "storage", None):
        text.append(f"  ·  {info.storage} weights", style="yellow")                 # the weights are stored smaller than the dtype they run in
    text.append(f"  ·  {info.context} context\n", style=DIM)
    text.append(f"{info.gpu}  ·  ", style=DIM)
    text.append(f"{fmt_size(info.resident)} resident", style="green")
    text.append("  ·  ", style=DIM)
    text.append(f"{fmt_size(info.streamed)} streamed", style="yellow")
    return text


def stream_reply(model, tokenizer, text: str, max_context: int, max_new_tokens: int, console: Console) -> Optional[Reply]:
    """Send one message, print the reply as it comes, and return its size and speed. Ctrl-C stops the reply; what came so far stays.
    Returns None (after saying why) when the message is too long for `max_context`."""
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    prompt, special = build_prompt(tokenizer, text)
    inputs = tokenizer(prompt, add_special_tokens=special, return_tensors="pt").to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    budget = token_budget(prompt_tokens, max_context, max_new_tokens)
    if budget <= 0:
        console.print(f"That message is {prompt_tokens} tokens; the context is {max_context}. Shorten it, or start with "
                      "a larger --max-context.", style="yellow", markup=False)
        return None

    stop = threading.Event()

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return stop.is_set()

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    made, failed = [], []

    def run():
        try:
            made.append(model.generate(**inputs, max_new_tokens=budget, streamer=streamer,
                                       stopping_criteria=StoppingCriteriaList([Stop()])))
        except BaseException as err:                              # reported in the main thread
            failed.append(err)
            streamer.end()

    worker = threading.Thread(target=run, daemon=True)
    shown, started = "", time.perf_counter()
    worker.start()
    interrupted = False
    with Live(console=console, refresh_per_second=8, vertical_overflow="visible", transient=True) as live:
        while True:
            try:
                for chunk in streamer:
                    shown += chunk
                    live.update(Tail(Padding(Markdown(shown), (0, 0, 0, 3))))
                break
            except KeyboardInterrupt:                             # stop the reply, then drain what is still coming
                interrupted = True
                stop.set()
    worker.join()
    if shown:
        console.print(Padding(Markdown(shown), (0, 0, 0, 3)))     # the whole reply, once, in place of the live area
    if failed:
        raise failed[0]
    new = made[0].shape[1] - prompt_tokens if made else 0
    return Reply(new, time.perf_counter() - started, interrupted)


BOX_WIDTH = 80                                         # the input box and the box of a sent message, at most this many columns
BORDER = "#3a3c42"
HINT = " ctrl-c stop a reply · ctrl-x or /exit leave · /help"
_history = None


def box_width(console: Console) -> int:
    return min(console.width, BOX_WIDTH)


def user_box(text: str, width: int) -> Panel:
    """The message that was sent, in a quiet box, as it stays on the screen above the reply."""
    return Panel(Text.assemble(("❯ ", CLAY), (text, "#f2f2ee")), box=ROUNDED, border_style=BORDER, width=width)


def ask(width: int, history, input=None, output=None) -> Optional[str]:
    """Read one message in a box with a clay border. Enter sends it; Ctrl-X, or Ctrl-D on an empty line, leaves (None); Ctrl-C clears
    the line; the up and down keys bring back earlier messages. The box is erased when the message is sent. `input` and `output`
    are for tests."""
    from prompt_toolkit import Application
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, VSplit, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style
    from prompt_toolkit.widgets import Frame, TextArea
    from prompt_toolkit.widgets.base import Border

    Border.HORIZONTAL, Border.VERTICAL = "─", "│"                  # rounded corners, as the other boxes have
    Border.TOP_LEFT, Border.TOP_RIGHT, Border.BOTTOM_LEFT, Border.BOTTOM_RIGHT = "╭", "╮", "╰", "╯"

    area = TextArea(multiline=False, wrap_lines=True, history=history, prompt=[("class:clay", " ❯ ")], style="class:input")
    keys = KeyBindings()

    @keys.add("enter")
    def _send(event):
        area.buffer.append_to_history()
        event.app.exit(result=area.text)

    @keys.add("c-x")
    def _leave(event):
        event.app.exit(result=None)

    @keys.add("c-d", filter=Condition(lambda: not area.text))
    def _eof(event):
        event.app.exit(result=None)

    @keys.add("c-c")
    def _clear(event):
        area.buffer.reset()

    style = Style.from_dict({"frame.border": CLAY, "clay": CLAY, "dim": DIM, "input": "#f2f2ee"})
    hint = Window(FormattedTextControl([("class:dim", HINT)]), height=1)
    box = VSplit([Frame(area, width=width), Window()])              # the box has its own width, and the rest of the line is empty
    layout = Layout(HSplit([box, hint]), focused_element=area)
    return Application(layout=layout, key_bindings=keys, style=style, full_screen=False, erase_when_done=True,
                       input=input, output=output).run()


def read_prompt(console: Console) -> Optional[str]:
    """One message from the person, or None when they leave (Ctrl-X, Ctrl-D, or the end of the input). In a terminal it is typed in
    a box, and the box becomes a quiet one with the message when it is sent."""
    global _history
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            from prompt_toolkit.history import InMemoryHistory
        except ImportError:
            raise SystemExit("The chat screen needs prompt_toolkit: pip install 'dumpsterpanda[chat]'") from None
        if _history is None:
            _history = InMemoryHistory()
        width = box_width(console)
        text = ask(width, _history)
        if text is not None and text.strip():
            console.print(user_box(text.strip(), width))
        return text
    try:
        return input("❯ ")
    except EOFError:
        return None


def run_session(console: Console, read: Callable[[], Optional[str]], reply: Callable[[str], Optional[Reply]]) -> None:
    """Read a message, answer it, and repeat until the person leaves. `reply` prints the answer and returns its Reply."""
    while True:
        console.print()
        line = read()
        if line is None:
            return
        line = line.strip()
        if not line:
            continue
        if line.lower() in EXIT:
            return
        if line.lower() == "/help":
            console.print(HELP, style=DIM, markup=False)
            continue
        answer = reply(line)
        if answer is not None:
            console.print(Padding(Text(stats_line(answer), style=DIM), (0, 0, 0, 3)))
