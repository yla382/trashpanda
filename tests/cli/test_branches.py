"""`trash-panda chat --branches N`: the outline, the messages for the parts, what is collected and shown, and the command's wiring.

The model is a fake: what is tested is the chat's side of it. The kernel for several rows is tested in tests/offload."""

import pytest

pytest.importorskip("typer")
pytest.importorskip("rich")
torch = pytest.importorskip("torch")

from rich.console import Console  # noqa: E402

from trash_panda.cli.chat import branches, session  # noqa: E402

from .test_chat import QWEN3_CONFIG, chat, isolated, make_model  # noqa: E402,F401   (isolated: the fixture that the chat tests use)


def test_the_plan_message_has_the_question_the_limit_and_the_marker():
    text = branches.plan_message("How do tides work?", 4)
    assert "How do tides work?" in text and "2 to 4" in text and branches.NO_OUTLINE in text


def test_a_message_of_a_few_words_gets_no_outline_and_the_request_says_when_to_refuse():
    assert not branches.wants_outline("hi") and not branches.wants_outline("thanks a lot") and not branches.wants_outline("Explain tides")
    assert branches.wants_outline("How do tides work?") and branches.wants_outline("Compare cats and dogs")
    text = branches.plan_message("hi there you", 4)
    assert "greeting" in text and "not sure" in text and branches.NO_OUTLINE in text


def test_an_outline_is_read_from_numbers_and_bullets_without_the_markdown():
    out = "Here:\n1. **The moon's pull**\n2) The sun:\n- Spring tides\n\nthanks"
    assert branches.parse_outline(out, 8) == ["The moon's pull", "The sun", "Spring tides"]
    assert branches.parse_outline("1. a\n2. b\n3. c\n4. d", 3) == ["a", "b", "c"]            # at most `branches`


def test_no_outline_when_the_model_says_so_or_gives_fewer_than_two_points():
    assert branches.parse_outline("NO_OUTLINE", 4) == [] and branches.parse_outline("no_outline.", 4) == []
    assert branches.parse_outline("1. only one", 4) == [] and branches.parse_outline("just prose", 4) == []
    assert branches.parse_outline("1. " + "x" * 300 + "\n2. b", 4)[0] == "x" * 120


def test_the_message_for_a_part_has_every_point_and_names_its_own():
    points = ["Moon", "Sun", "Springs"]
    text = branches.section_message("How do tides work?", points, 1)
    assert "How do tides work?" in text and "1. Moon\n2. Sun\n3. Springs" in text and 'Write only part 2, "Sun"' in text


def test_a_first_line_that_only_repeats_the_title_is_dropped():
    assert branches.without_title("Suitability for Homes", "**Suitability for Homes**\nDogs need space.") == "Dogs need space."
    assert branches.without_title("Suitability for Homes", "3. Suitability for homes:\nDogs need space.") == "Dogs need space."
    assert branches.without_title("Homes", "Dogs need space.\nCats do not.") == "Dogs need space.\nCats do not."
    assert branches.without_title("Homes", "") == ""


def test_the_streamer_collects_each_row_stops_at_the_end_token_and_ignores_the_prompt():
    s = branches.BranchStreamer(2, [9, 8])
    s.put(torch.tensor([[1, 2], [3, 4]]))                                  # the prompt
    s.put(torch.tensor([5, 6]))
    s.put(torch.tensor([9, 7]))                                            # row 0 ends
    assert s.snapshot() == ([[5], [6, 7]], [True, False])
    s.put(torch.tensor([0, 9]))                                            # row 0 is padding now, row 1 ends
    assert s.snapshot() == ([[5], [6, 7]], [True, True])
    t = branches.BranchStreamer(2, 9)
    t.put(torch.tensor([1, 2]))
    t.end()                                                                # the end of generate(): every part is finished
    assert t.snapshot() == ([[1], [2]], [True, True])
    assert branches.BranchStreamer(1, 5).eos == {5}                        # a single id, not a list


def text_of(group):
    console = Console(record=True, width=80)
    console.print(group)
    return console.export_text()


def test_the_view_shows_parts_in_order_up_to_the_first_one_that_is_not_finished():
    out = text_of(branches.view(["A", "B", "C", "D"], ["one", "two so far", "", "done early"], [True, False, False, True]))
    assert "1. A" in out and "one" in out and "2. B" in out and "two so far" in out
    assert "3. C" not in out and "4. D" not in out and "2 more parts being written in parallel" in out
    everything = text_of(branches.view(["A", "B"], ["one", "two"], [True, True]))
    assert "2. B" in everything and "more part" not in everything
    assert "1 more part being written in parallel" in text_of(branches.view(["A", "B"], ["x", ""], [False, False]))


def test_the_stats_line_says_how_many_parts_were_written_in_parallel():
    assert session.stats_line(session.Reply(400, 4.0, parts=4)) == "400 tokens · 100.0 tok/s · 4.0 s · 4 parts in parallel"
    assert session.stats_line(session.Reply(41, 25.6)) == "41 tokens · 1.6 tok/s · 26 s"


# -- the command

def test_the_parts_share_the_context_and_one_branch_means_none(monkeypatch, tmp_path):
    seen = []

    def fake_load(folder, max_context, max_vram=None, fp8=False, max_batch=1):
        seen.append((max_context, max_batch))
        raise OSError("stop here")

    folder = make_model(tmp_path / "m", config=QWEN3_CONFIG, size=10)
    monkeypatch.setattr("trash_panda.cli.chat.load_model", fake_load)
    monkeypatch.setattr("trash_panda.cli.chat.find_or_fetch", lambda source, confirm: folder)
    chat(folder, "--branches", "4", "--max-context", "4096")
    chat(folder, "--branches", "1", "--max-context", "4096")
    chat(folder, "--max-context", "4096")
    chat(folder, "--branches", "3", "--max-context", "1000")                # 333 each; 999 in all
    assert seen == [(1024, 4), (4096, 1), (4096, 1), (333, 3)]


def test_too_little_context_for_the_parts_is_refused_before_loading(monkeypatch, tmp_path):
    folder = make_model(tmp_path / "m", config=QWEN3_CONFIG, size=10)
    monkeypatch.setattr("trash_panda.cli.chat.find_or_fetch", lambda source, confirm: folder)
    result, out = chat(folder, "--branches", "8", "--max-context", "512")
    assert result.exit_code == 1 and "too small for 8 parts" in out
    assert chat(folder, "--branches", "9")[0].exit_code != 0                 # more than the kernel takes at once


# -- the answer, with a fake model

class Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    chat_template = "t"
    eos_token_id = 9
    pad_token = "<pad>"
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        return messages[0]["content"]

    def __call__(self, prompts, add_special_tokens=False, return_tensors=None, padding=False):
        rows = [prompts] if isinstance(prompts, str) else list(prompts)
        assert self.padding_side == ("left" if len(rows) > 1 else "right") or isinstance(prompts, str)
        return Batch(input_ids=torch.ones(len(rows), 10, dtype=torch.long), attention_mask=torch.ones(len(rows), 10, dtype=torch.long))

    def decode(self, ids, skip_special_tokens=True):
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return ids_to_text(ids)


def ids_to_text(ids):
    words = {1: "alpha ", 2: "beta ", 3: "gamma "}
    return "".join(words.get(i, "") for i in ids)


class FakeModel:
    device = "cpu"

    def __init__(self, outline):
        self.outline = outline
        self.calls = []

    class generation_config:
        eos_token_id = [9]

    def generate(self, input_ids, attention_mask=None, max_new_tokens=0, do_sample=None, streamer=None, stopping_criteria=None, **kw):
        rows = input_ids.shape[0]
        self.calls.append((rows, max_new_tokens, do_sample))
        if streamer is None:                                              # the outline, or a reply as one piece
            return torch.cat([input_ids, torch.tensor([[7]] * rows)], dim=1)
        for step in range(3):
            streamer.put(torch.tensor([row + 1 for row in range(rows)]))
        streamer.put(torch.tensor([9] * rows))
        streamer.end()
        return input_ids


def run_branches(outline_text, rows_wanted=3, max_context=3000):
    pytest.importorskip("transformers")
    tok = FakeTokenizer()
    tok.decode_outline = outline_text
    model = FakeModel(outline_text)
    original = tok.decode

    def decode(ids, skip_special_tokens=True):
        if hasattr(ids, "shape") and ids.dim() == 1 and ids.tolist() == [7]:
            return outline_text                                           # the one token that the plan stage made stands for the outline
        return original(ids, skip_special_tokens)

    tok.decode = decode
    console = Console(record=True, width=100)
    singles = []

    def single(text):
        singles.append(text)
        return session.Reply(5, 1.0)

    answer = branches.stream_branches(model, tok, "Why does this happen?", rows_wanted, max_context, 64, console, single)
    return answer, model, singles, console.export_text()


def test_an_outline_gives_one_batch_with_a_row_for_each_point_and_the_parts_on_the_screen():
    answer, model, singles, out = run_branches("1. First\n2. Second\n3. Third")
    assert singles == [] and answer.parts == 3 and answer.tokens == 9
    assert model.calls[0] == (1, 88, False) and model.calls[1][0] == 3        # the outline, then three sequences in one batch
    assert "1. First" in out and "3. Third" in out and "alpha" in out and "beta" in out and "gamma" in out


def test_a_greeting_is_answered_as_one_piece_without_asking_for_an_outline():
    pytest.importorskip("transformers")
    model = FakeModel("1. A\n2. B")
    singles = []
    answer = branches.stream_branches(model, FakeTokenizer(), "hi", 4, 3000, 64, Console(record=True), lambda t: singles.append(t) or session.Reply(2, 0.5))
    assert singles == ["hi"] and model.calls == [] and answer.parts == 0


def test_no_outline_answers_as_one_piece_and_keeps_the_time_of_the_plan():
    answer, model, singles, out = run_branches("NO_OUTLINE")
    assert singles == ["Why does this happen?"] and answer.parts == 0 and answer.tokens == 5 and answer.seconds >= 1.0
    assert len(model.calls) == 1


def test_no_room_for_the_parts_answers_as_one_piece():
    answer, model, singles, out = run_branches("1. A\n2. B\n3. C", max_context=60)
    assert singles == ["Why does this happen?"] and answer.parts == 0
