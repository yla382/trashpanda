"""Parallel parts: one answer written as several sections at the same time (`trash-panda chat --branches N`).

Decoding one token is bound by reading the weights, and reading them once serves up to 16 sequences about as well as one (the fp8
kernel for several rows, offload/fp8_kernel.py). So the chat first asks the model for a short outline, then writes every point of
it as a section of its own, all in one batch, and shows the sections in order. A question that does not split into parts (code, a
story, a short fact) gets no outline and is answered as one piece, as without `--branches`.

The text of the messages and the reading of the outline are plain functions, so they are tested without a model."""

from __future__ import annotations

import re
import threading
import time
from typing import Callable, List, Optional

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.text import Text

from .banner import DIM
from .session import Reply, Tail, build_prompt

MAX_BRANCHES = 8
NO_OUTLINE = "NO_OUTLINE"
POINT_TOKENS = 24                  # what the outline may spend on each point
MIN_SECTION_TOKENS = 16            # a section that would get less than this is not worth the batch: the answer is written as one piece


MIN_OUTLINE_WORDS = 4              # a shorter message (a greeting, "thanks", "explain tides") is answered as one piece, with no outline


def wants_outline(question: str) -> bool:
    """Whether `question` is worth asking for an outline: a message of a few words is a greeting or a one-line request."""
    return len(question.split()) >= MIN_OUTLINE_WORDS


def plan_message(question: str, branches: int) -> str:
    """The message that asks for the outline of an answer to `question`, in at most `branches` points."""
    return (f"Question: {question}\n\n"
            f"Decide how to answer this question. If a good answer has 2 to {branches} separate parts about the subject of the "
            f"question that can be written independently of each other (for example the steps of an explanation or the sides of a "
            f"comparison), reply with a numbered list of those parts: one line each, only a short title that names the subject, "
            f"no other text. "
            f"Reply with exactly {NO_OUTLINE} instead when the message is a greeting, thanks or small talk, when it asks for code, "
            f"a story, a calculation or a short fact, when it can be answered in a few sentences, or when you are not sure.")


_POINT = re.compile(r"^\s*(?:\d+\s*[.):]|[-*•])\s*(.+?)\s*$")


def parse_outline(text: str, branches: int) -> List[str]:
    """The points of the outline in `text`, at most `branches` of them; [] when the model said there is no outline or gave fewer
    than two points."""
    if re.search(rf"\b{NO_OUTLINE}\b", text, flags=re.IGNORECASE):
        return []
    points: List[str] = []
    for line in text.splitlines():
        found = _POINT.match(line)
        if not found:
            continue
        title = found.group(1).replace("**", "").replace("__", "").strip().rstrip(":").strip()
        if title:
            points.append(title[:120])
    return points[:branches] if len(points) >= 2 else []


def section_message(question: str, points: List[str], index: int) -> str:
    """The message that asks for part `index` (from 0) of the answer, knowing all the parts."""
    parts = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(points))
    return (f"Question: {question}\n\n"
            f"The answer is written in {len(points)} parts, by different writers:\n{parts}\n\n"
            f"Write only part {index + 1}, \"{points[index]}\". Do not write the other parts, a title, a greeting, an introduction "
            f"or a conclusion for the whole answer. Be clear and concise.")


def without_title(point: str, body: str) -> str:
    """`body` without its first line when that line only repeats the title of the part (the model sometimes writes it again)."""
    def plain(text: str) -> str:
        return re.sub(r"[^\w ]", "", re.sub(r"^\W*\d+[.)]", "", text)).strip().lower()     # no number, markdown, dots or colons

    first, _, rest = body.partition("\n")
    return rest.strip() if plain(first) and plain(first) == plain(point) else body


def clean(text: str) -> str:
    """Text decoded from part of a token sequence: without the replacement character that a half-written letter leaves."""
    return text.rstrip("�").strip()


class BranchStreamer:
    """Collects the tokens that generate() makes for each sequence of a batch (it asks for put() with one token per sequence)."""

    def __init__(self, rows: int, eos_ids):
        self.tokens: List[List[int]] = [[] for _ in range(rows)]
        self.done = [False] * rows
        self.eos = {int(i) for i in (eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]) if i is not None}
        self.lock = threading.Lock()

    def put(self, value) -> None:
        if value.dim() != 1:                                      # the prompt, not new tokens
            return
        with self.lock:
            for row, token in enumerate(value.tolist()):
                if self.done[row]:
                    continue                                      # what a finished sequence is padded with
                if token in self.eos:
                    self.done[row] = True
                else:
                    self.tokens[row].append(token)

    def end(self) -> None:
        with self.lock:
            self.done = [True] * len(self.done)

    def snapshot(self):
        with self.lock:
            return [list(t) for t in self.tokens], list(self.done)


def view(points: List[str], texts: List[str], done: List[bool]):
    """What is on the screen: the sections in order up to the first one that is not finished, which is shown as it grows, and a
    line about the ones that are still being written."""
    shown: List = []
    for i, point in enumerate(points):
        body = texts[i]
        shown.append(Padding(Markdown(f"**{i + 1}. {point}**\n\n{body}" if body else f"**{i + 1}. {point}**"), (0, 0, 1, 3)))
        if not done[i]:
            break
    waiting = len(points) - len(shown)
    if waiting > 0:
        shown.append(Padding(Text(f"{waiting} more part{'s' if waiting != 1 else ''} being written in parallel ...", style=DIM), (0, 0, 0, 3)))
    return Group(*shown)


def eos_ids(model, tokenizer):
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    return ids if ids is not None else tokenizer.eos_token_id


def make_outline(model, tokenizer, question: str, branches: int, max_context: int) -> Optional[List[str]]:
    """Ask the model for the outline (no sampling, so that the list can be read). None when the question is too long for the
    context; [] when there is no outline."""
    prompt, special = build_prompt(tokenizer, plan_message(question, branches))
    inputs = tokenizer(prompt, add_special_tokens=special, return_tensors="pt").to(model.device)
    length = inputs["input_ids"].shape[1]
    room = min(POINT_TOKENS * branches + 16, max_context - length)
    if room < POINT_TOKENS:
        return None
    made = model.generate(**inputs, max_new_tokens=room, do_sample=False)
    return parse_outline(tokenizer.decode(made[0, length:], skip_special_tokens=True), branches)


def stream_branches(model, tokenizer, text: str, branches: int, max_context: int, max_new_tokens: int, console: Console,
                    single: Callable[[str], Optional[Reply]]) -> Optional[Reply]:
    """Answer `text` as parallel sections. `max_context` is the room for the caches of all the sequences together, and
    `max_new_tokens` the longest section. When the question has no outline, or there is not room for the sections, `single`
    answers it as one piece."""
    started = time.perf_counter()
    if not wants_outline(text):
        return as_one_piece(single, text, started)
    with console.status("planning the parts ...", spinner="dots"):
        points = make_outline(model, tokenizer, text, branches, max_context)
    if not points:
        return as_one_piece(single, text, started)

    prompts = [build_prompt(tokenizer, section_message(text, points, i)) for i in range(len(points))]
    special = prompts[0][1]
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    try:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        inputs = tokenizer([p for p, _ in prompts], add_special_tokens=special, return_tensors="pt", padding=True).to(model.device)
    finally:
        tokenizer.padding_side = side
    rows, length = inputs["input_ids"].shape
    budget = min(max_new_tokens, max_context // rows - length)
    if budget < MIN_SECTION_TOKENS:
        return as_one_piece(single, text, started)

    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    stop = threading.Event()

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device)

    streamer = BranchStreamer(rows, eos_ids(model, tokenizer))
    failed = []

    def run():
        try:
            model.generate(**inputs, max_new_tokens=budget, streamer=streamer, stopping_criteria=StoppingCriteriaList([Stop()]))
        except BaseException as err:                              # reported in the main thread
            failed.append(err)
            streamer.end()

    def screen():
        tokens, done = streamer.snapshot()
        texts = [without_title(points[i], clean(tokenizer.decode(t, skip_special_tokens=True))) if t else "" for i, t in enumerate(tokens)]
        return view(points, texts, done)

    worker = threading.Thread(target=run, daemon=True)
    interrupted = False
    worker.start()
    with Live(console=console, refresh_per_second=8, vertical_overflow="visible", transient=True) as live:
        while worker.is_alive():
            try:
                live.update(Tail(screen()))
                worker.join(0.1)
            except KeyboardInterrupt:                             # stop every part, then show what came so far
                interrupted = True
                stop.set()
    console.print(screen())                                       # the whole answer, once, in place of the live area
    if failed:
        raise failed[0]
    tokens, _ = streamer.snapshot()
    return Reply(sum(len(t) for t in tokens), time.perf_counter() - started, interrupted, parts=rows)


def as_one_piece(single: Callable[[str], Optional[Reply]], text: str, started: float) -> Optional[Reply]:
    """Answer `text` without parts; the seconds that went into the outline are added to the ones of the answer."""
    planned = time.perf_counter() - started
    answer = single(text)
    return None if answer is None else Reply(answer.tokens, answer.seconds + planned, answer.stopped)
