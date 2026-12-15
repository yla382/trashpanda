"""`trash-panda chat` up to choosing a model: the folder setting, finding models, the banner, the list and the command."""

import json
import os

import pytest

pytest.importorskip("typer")
pytest.importorskip("rich")

from typer.testing import CliRunner  # noqa: E402

from trash_panda.cli.app import app  # noqa: E402
from trash_panda.cli.chat import banner, models, picker, settings  # noqa: E402

from .helpers import plain  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No TRASH_PANDA_ or Hugging Face variable from the machine, a home for the settings file, and a Hugging Face cache that is empty."""
    for name in list(os.environ):
        if name.upper().startswith(("TRASH_PANDA_", "HF_", "HUGGINGFACE_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("TRASH_PANDA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setattr("trash_panda.cli.chat.require_libraries", lambda: None)       # the tests have no transformers
    monkeypatch.setattr("trash_panda.cli.chat.free_vram", lambda: None)               # and no GPU: nothing is said about fitting
    monkeypatch.setattr("trash_panda.cli.chat.fit.free_vram", lambda: None)
    return tmp_path


def make_model(folder, config=None, weights=("model.safetensors",), size=10):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config if config is not None else {"model_type": "llama"}))
    for name in weights:
        (folder / name).write_bytes(b"0" * size)
    return folder


def make_cached(root, repo, size=10, revision="abc"):
    """A model the way the Hub cache keeps it: the files of a snapshot are links to blobs."""
    repo_dir = root / ("models--" + repo.replace("/", "--"))
    blobs, snap = repo_dir / "blobs", repo_dir / "snapshots" / revision
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    (blobs / "w").write_bytes(b"0" * size)
    (blobs / "c").write_text(json.dumps({"model_type": "llama"}))
    (snap / "model.safetensors").symlink_to(blobs / "w")
    (snap / "config.json").symlink_to(blobs / "c")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(revision)
    return snap


# -- the folder setting

def test_without_any_setting_the_folder_is_the_hugging_face_cache(isolated):
    assert settings.model_dir() == isolated / "hf"
    assert settings.is_hf_cache(settings.model_dir())


def test_hf_home_and_the_default_place_of_the_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hfhome"))
    assert settings.hf_cache_dir() == tmp_path / "hfhome" / "hub"
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert settings.hf_cache_dir() == tmp_path / "xdg" / "huggingface" / "hub"


def test_the_folder_comes_from_the_argument_then_the_environment_then_the_saved_file(monkeypatch, tmp_path):
    settings.save_model_dir(tmp_path / "saved")
    assert settings.model_dir() == tmp_path / "saved"
    monkeypatch.setenv(settings.ENV, str(tmp_path / "env"))
    assert settings.model_dir() == tmp_path / "env"
    assert settings.model_dir(tmp_path / "arg") == tmp_path / "arg"
    monkeypatch.setenv(settings.ENV, "  ")                       # an empty variable counts as not set
    assert settings.model_dir() == tmp_path / "saved"


def test_saving_none_or_the_cache_puts_the_cache_back_and_keeps_the_other_keys(tmp_path):
    settings.save_model_dir(tmp_path / "saved")
    settings.save_profile({**settings.load_profile(), "other": 1})
    settings.save_model_dir(None)
    assert settings.load_profile() == {"other": 1} and settings.model_dir() == tmp_path / "hf"
    settings.save_model_dir(tmp_path / "saved")
    assert settings.load_profile() == {"other": 1, "model_dir": str(tmp_path / "saved")}
    settings.save_model_dir(settings.hf_cache_dir())
    assert settings.load_profile() == {"other": 1} and settings.model_dir() == tmp_path / "hf"


def test_a_broken_profile_is_ignored(tmp_path):
    settings.settings_file().parent.mkdir(parents=True, exist_ok=True)
    settings.settings_file().write_text("{ not json")
    assert settings.saved_model_dir() is None
    settings.settings_file().write_text(json.dumps({"model_dir": 3}))
    assert settings.saved_model_dir() is None


def test_the_home_folder_is_shortened_to_a_tilde(tmp_path):
    assert settings.shorten(settings.Path.home() / "models") == "~" + os.sep + "models"
    assert settings.shorten(tmp_path / "x") == str(tmp_path / "x")


# -- finding models

def test_a_missing_or_empty_folder_has_no_models(tmp_path):
    assert models.find_models(tmp_path / "nope") == [] and models.find_models(tmp_path) == []


def test_models_of_the_hub_cache_get_their_repo_name_and_the_size_of_their_weights(tmp_path):
    root = tmp_path / "cache"
    snap = make_cached(root, "Qwen/Qwen3-8B", size=1234)
    found = models.find_models(root)
    assert [(m.name, m.path, m.size) for m in found] == [("Qwen/Qwen3-8B", snap, 1234)]


def test_the_snapshot_that_refs_main_names_wins_and_a_repo_without_a_model_is_left_out(tmp_path):
    root = tmp_path / "cache"
    make_cached(root, "a/b", size=1, revision="old")
    new = make_model(root / "models--a--b" / "snapshots" / "new", size=2)
    (root / "models--a--b" / "refs" / "main").write_text("new")
    (root / "models--c--d" / "snapshots" / "x").mkdir(parents=True)             # only a config, or nothing
    (root / "datasets--e--f" / "snapshots" / "y").mkdir(parents=True)
    assert [(m.name, m.path) for m in models.find_models(root)] == [("a/b", new)]


def test_plain_folders_are_found_one_and_two_levels_deep_and_sorted(tmp_path):
    make_model(tmp_path / "zeta")
    make_model(tmp_path / "Alpha")
    make_model(tmp_path / "meta" / "llama-3")
    (tmp_path / "notes").mkdir()
    assert [m.name for m in models.find_models(tmp_path)] == ["Alpha", "meta/llama-3", "zeta"]


def test_a_folder_that_is_itself_a_model_is_listed_alone(tmp_path):
    make_model(tmp_path / "mine")
    assert [m.name for m in models.find_models(tmp_path / "mine")] == ["mine"]


def test_diffusers_pipelines_and_folders_without_readable_weights_are_not_listed(tmp_path):
    make_model(tmp_path / "pipe")
    (tmp_path / "pipe" / "model_index.json").write_text("{}")
    make_model(tmp_path / "component", config={"_diffusers_version": "0.30"})
    make_model(tmp_path / "gguf", weights=("model.gguf",))
    make_model(tmp_path / "other-name", weights=("pytorch_model.safetensors",))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "config.json").write_text("{ not json")
    (tmp_path / "broken" / "model.safetensors").write_bytes(b"0")
    assert models.find_models(tmp_path) == []


def test_shards_are_summed_and_a_plain_file_beats_a_variant(tmp_path):
    make_model(tmp_path / "sharded", weights=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), size=5)
    make_model(tmp_path / "both", weights=("model.safetensors", "model.fp16.safetensors"), size=7)
    make_model(tmp_path / "variant", weights=("model.fp16.safetensors",), size=3)
    sizes = {m.name: m.size for m in models.find_models(tmp_path)}
    assert sizes == {"both": 7, "sharded": 10, "variant": 3}


def test_a_snapshot_of_the_cache_is_shown_by_its_repo_name_and_other_folders_by_their_own():
    assert models.display_name("/c/models--Qwen--Qwen3-8B/snapshots/abc123") == "Qwen/Qwen3-8B"
    assert models.display_name("/models/llama-3.1-8b") == "llama-3.1-8b"
    assert models.display_name("/a/snapshots/abc") == "abc"                  # not in a cache


def test_sizes_are_written_in_gb_or_mb():
    assert models.fmt_size(16_400_000_000) == "16.4 GB" and models.fmt_size(250_000_000) == "0.2 GB"
    assert models.fmt_size(50_000_000) == "50 MB"


# -- the banner

def test_the_banner_is_five_rows_of_the_same_width_and_then_the_tagline():
    assert len({len(" ".join(row)) for row in banner.ROWS}) == 1 and banner.WIDTH == 65
    lines = banner.banner_lines(80, "1.2.3")
    assert len(lines) == 6 and all(len(l.plain) == 65 for l in lines[:5])
    assert lines[-1].plain == f"{banner.TAGLINE} · v1.2.3"


def test_the_letters_spell_the_name():
    first = [trash for trash, _, _ in banner.ROWS]
    assert first[0].startswith("█████ ████ ") and banner.ROWS[2][1].strip() == "███"       # a T and an R; the hyphen is on the middle row


def test_a_narrow_terminal_gets_the_plain_name():
    lines = banner.banner_lines(64, "1.2.3")
    assert [l.plain for l in lines][0] == "trash-panda" and len(lines) == 2


# -- the list

def found(name, size):
    return models.FoundModel(name, models.Path("/m/" + name), size)


def text(pieces):
    return "".join(t for _, t in pieces)


def test_the_list_marks_the_chosen_row_and_ends_with_other_and_the_keys():
    rows = [found("Qwen/Qwen3-8B", 16_400_000_000), found("small", 250_000_000)]
    lines = text(picker.render(rows, 1, 60)).splitlines()
    assert lines[0].startswith("╭") and lines[0].endswith("╮") and lines[-2].startswith("╰")
    assert "Qwen/Qwen3-8B" in lines[1] and "16.4 GB" in lines[1] and "❯" not in lines[1]
    assert "❯ small" in lines[2] and "0.2 GB" in lines[2]
    assert picker.OTHER in lines[3] and picker.HINT in lines[-1]
    assert {len(l) for l in lines[:-1]} == {60}                         # a box with straight sides


def test_a_long_name_is_cut_to_fit_and_a_list_without_models_is_just_other():
    lines = text(picker.render([found("x" * 100, 5_000_000_000)], 0, 50)).splitlines()
    assert "…" in lines[1] and "5.0 GB" in lines[1] and {len(l) for l in lines[:-1]} == {50}
    lines = text(picker.render([], 0, 50)).splitlines()
    assert "❯ " + picker.OTHER in lines[1] and len(lines) == 4


# -- the command

@pytest.fixture
def chosen(monkeypatch):
    """The models that the command went on to find, in the order it asked: the screens are tested here, not the loading, and
    nothing may go to the Hub."""
    asked = []
    monkeypatch.setattr("trash_panda.cli.chat.find_or_fetch", lambda source, confirm: asked.append(str(source)))
    return asked


def chat(*args, answers=""):
    result = CliRunner().invoke(app, ["chat", *map(str, args)], input=answers)
    return result, " ".join(plain(result.output).split())


def test_choosing_a_model_by_number_goes_on_with_its_folder(tmp_path, chosen):
    snap = make_cached(tmp_path / "cache", "Qwen/Qwen3-8B")
    make_model(tmp_path / "cache" / "plain")
    result, out = chat("--models-dir", tmp_path / "cache", answers="2\n")      # plain, Qwen/Qwen3-8B: by name, ignoring case
    assert result.exit_code == 0 and "Models in" in out and "Qwen/Qwen3-8B" in out and "plain" in out
    assert chosen == [str(snap)] and "Nothing downloaded." in out


def test_the_default_folder_is_the_cache_and_it_says_so(isolated, chosen):
    make_cached(isolated / "hf", "a/b")
    result, out = chat(answers="q\n")
    assert "(Hugging Face cache)" in out and "a/b" in out and chosen == [] and result.exit_code == 0


def test_an_empty_folder_says_so_and_other_takes_what_is_typed(tmp_path, chosen):
    result, out = chat("--models-dir", tmp_path, answers="o\nQwen/Qwen3-4B\n")
    assert "No models found in this folder." in out and chosen == ["Qwen/Qwen3-4B"] and "(this run only)" in out


def test_other_with_a_folder_lists_the_models_in_it_for_this_run_only(tmp_path, chosen):
    make_model(tmp_path / "elsewhere" / "llama")
    make_model(tmp_path / "elsewhere" / "mistral")
    result, out = chat(answers=f"o\n{tmp_path / 'elsewhere'}\nn\n2\n")
    assert "as your default folder from now on?" in out
    assert f"Models in {tmp_path / 'elsewhere'} (this run only)" in out and "llama" in out
    assert chosen == [str(tmp_path / "elsewhere" / "mistral")]
    assert settings.saved_model_dir() is None                          # the default is not changed


def test_other_with_a_folder_saves_it_as_the_default_when_the_answer_is_yes(tmp_path, chosen):
    make_model(tmp_path / "elsewhere" / "llama")
    settings.save_profile({"other": 1})
    result, out = chat(answers=f"o\n{tmp_path / 'elsewhere'}\ny\n1\n")
    assert "Saved." in out and f"Models in {tmp_path / 'elsewhere'} 1) llama" in out and "(this run only)" not in out
    assert settings.model_dir() == tmp_path / "elsewhere" and settings.load_profile()["other"] == 1


def test_other_with_a_folder_that_is_a_model_chooses_it_without_a_list(tmp_path, chosen):
    make_model(tmp_path / "mine")
    result, out = chat(answers=f"o\n{tmp_path / 'mine'}\n")
    assert chosen == [str(tmp_path / "mine")] and out.count("Models in") == 1


def test_other_with_a_folder_without_models_says_so_and_asks_again(tmp_path, chosen):
    (tmp_path / "empty").mkdir()
    result, out = chat(answers=f"o\n{tmp_path / 'empty'}\nq\n")
    assert out.count("No models found in this folder.") == 2 and "(this run only)" in out and chosen == []


def test_other_with_text_that_is_neither_goes_back_and_an_empty_answer_goes_back(tmp_path, chosen):
    make_model(tmp_path / "m")
    result, out = chat("--models-dir", tmp_path, answers="o\nnot a place\no\n\n1\n")
    assert "is not a folder or a Hub repo id (owner/name)." in out and out.count("Models in") == 3 and len(chosen) == 1


def test_a_model_given_on_the_command_line_skips_the_list(chosen):
    result, out = chat("some/model")
    assert chosen == ["some/model"] and "Models in" not in out


def test_a_wrong_answer_is_asked_again(tmp_path, chosen):
    make_model(tmp_path / "m")
    result, out = chat("--models-dir", tmp_path, answers="7\nhello\n1\n")
    assert out.count("Type a number") == 2 and len(chosen) == 1


def test_e_saves_a_new_folder_and_the_list_shows_its_models(tmp_path, chosen):
    make_model(tmp_path / "mine" / "llama")
    result, out = chat(answers=f"e\n{tmp_path / 'mine'}\n1\n")
    assert f"Models in {tmp_path / 'mine'}" in out and len(chosen) == 1
    assert settings.model_dir() == tmp_path / "mine"


def test_e_with_cache_puts_the_cache_back_and_a_missing_folder_changes_nothing(tmp_path):
    settings.save_model_dir(tmp_path)
    result, out = chat(answers=f"e\n{tmp_path / 'missing'}\nq\n")
    assert "is not a folder; nothing changed." in out and settings.model_dir() == tmp_path
    chat(answers="e\ncache\nq\n")
    assert settings.saved_model_dir() is None


def test_the_banner_is_printed_and_the_help_lists_the_command(chosen):
    result, out = chat("some/model")
    assert "run models bigger than your GPU" in out
    assert "chat" in " ".join(plain(CliRunner().invoke(app, ["--help"]).output).split())


# -- whether a model fits

from trash_panda.cli.chat import fit  # noqa: E402

QWEN3_CONFIG = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096}


def test_the_cache_is_worked_out_from_the_config_and_is_zero_when_it_cannot_be(tmp_path):
    make_model(tmp_path / "q", config=QWEN3_CONFIG)
    assert fit.cache_estimate(tmp_path / "q", 1000) == 147_456_000
    make_model(tmp_path / "nested", config={"text_config": QWEN3_CONFIG})
    assert fit.cache_estimate(tmp_path / "nested", 1000) == 147_456_000
    make_model(tmp_path / "odd", config={"num_hidden_layers": 2, "layer_types": ["full_attention", "sliding_attention"]})
    assert fit.cache_estimate(tmp_path / "odd", 1000) == 0 and fit.cache_estimate(tmp_path / "none", 1000) == 0


def test_a_model_fits_when_the_weights_the_cache_and_the_headroom_fit_in_the_free_vram(tmp_path):
    small = models.FoundModel("small", make_model(tmp_path / "s", config=QWEN3_CONFIG), 6_200_000_000)
    big = models.FoundModel("big", make_model(tmp_path / "b", config=QWEN3_CONFIG), 16_400_000_000)
    marked = fit.mark_fit([small, big], 8_000_000_000, 1000)             # 6.2 + 0.15 + 1.0 GB fits in 8 GB, 16.4 does not
    assert [m.fits for m in marked] == [True, False]
    assert [m.fits for m in fit.mark_fit([small], 7_300_000_000, 1000)] == [False]      # 6.2 + 0.147 + 1.0 = 7.35 GB
    assert fit.mark_fit([small, big], None, 1000) == [small, big] and small.fits is None     # no GPU: nothing is said


def test_the_list_shows_streams_or_fits_on_the_gpu_next_to_the_size():
    rows = [models.FoundModel("big", models.Path("/m/big"), 16_400_000_000, False),
            models.FoundModel("small", models.Path("/m/small"), 6_200_000_000, True)]
    lines = text(picker.render(rows, 0, 70)).splitlines()
    assert "16.4 GB" in lines[1] and lines[1].rstrip(" │").endswith("streams")
    assert "6.2 GB" in lines[2] and lines[2].rstrip(" │").endswith("fits on the GPU")
    assert {len(l) for l in lines[:-1]} == {70}
    styles = [style for style, piece in picker.render(rows, 0, 70) if piece.strip() in ("streams", "fits on the GPU")]
    assert styles == ["class:warn", "class:ok"]


def test_a_list_without_fit_information_has_no_third_column():
    lines = text(picker.render([found("m", 6_200_000_000)], 0, 50)).splitlines()
    assert "streams" not in lines[1] and "fits" not in lines[1]


def test_the_command_marks_the_models_with_the_free_vram(tmp_path, monkeypatch, chosen):
    make_model(tmp_path / "small", config=QWEN3_CONFIG, size=10)
    monkeypatch.setattr("trash_panda.cli.chat.free_vram", lambda: 100)
    result, out = chat("--models-dir", tmp_path, answers="q\n")
    assert "1) small" in out and "streams" in out                         # 10 bytes + 1 GB headroom does not fit in 100 bytes


def test_a_model_streams_in_its_own_dtype_when_weights_cache_and_headroom_do_not_fit(tmp_path):
    folder = make_model(tmp_path / "m", config=QWEN3_CONFIG, size=6_200_000_000 // 1000)       # 6.2 MB stands in for 6.2 GB
    big = make_model(tmp_path / "big", config=QWEN3_CONFIG, size=10)
    assert fit.streams_in_bf16(big, 1000, free=10 ** 12) is False
    assert fit.streams_in_bf16(big, 1000, free=1000) is True                 # 1 GB of headroom alone does not fit in 1000 bytes
    assert fit.streams_in_bf16(folder, 1000, free=10 ** 12) is False
    assert fit.streams_in_bf16(tmp_path / "nothing", 1000, free=10 ** 12) is None      # no weights in it


def test_nothing_is_said_without_a_gpu(tmp_path):
    folder = make_model(tmp_path / "m", config=QWEN3_CONFIG, size=10)
    assert fit.streams_in_bf16(folder, 1000) is None                          # the fixture of these tests has no free VRAM


def chat_loading(monkeypatch, tmp_path, free, *args):
    """Run `chat <model>` with a model of 10 bytes and `free` bytes of VRAM; returns the arguments that load_model was given."""
    folder = make_model(tmp_path / "m", config=QWEN3_CONFIG, size=10)
    asked = []

    def fake_load(folder, max_context, max_vram=None, fp8=False, max_batch=1):
        asked.append(fp8)
        raise OSError("stop here")

    monkeypatch.setattr("trash_panda.cli.chat.fit.free_vram", lambda: free)
    monkeypatch.setattr("trash_panda.cli.chat.load_model", fake_load)
    monkeypatch.setattr("trash_panda.cli.chat.find_or_fetch", lambda source, confirm: folder)
    result, out = chat(folder, *args)
    assert "Could not load" in out
    return asked


def test_fp8_is_used_in_the_chat_only_when_the_model_would_stream(monkeypatch, tmp_path):
    assert chat_loading(monkeypatch, tmp_path, 10 ** 12) == [False]           # fits: kept as it is
    assert chat_loading(monkeypatch, tmp_path, 1000) == [True]                # does not fit: stored as fp8
    assert chat_loading(monkeypatch, tmp_path, None) == [False]               # no GPU: nothing is said, nothing changes


def test_the_flag_decides_when_it_is_given(monkeypatch, tmp_path):
    assert chat_loading(monkeypatch, tmp_path, 10 ** 12, "--fp8") == [True]
    assert chat_loading(monkeypatch, tmp_path, 1000, "--no-fp8") == [False]


def test_the_header_says_when_the_weights_are_stored_as_fp8():
    info = load.SimpleNamespace(name="m", dtype="bf16", context=4096, gpu="GPU", resident=9_400_000_000, streamed=0, storage="fp8")
    assert "m  ·  bf16  ·  fp8 weights  ·  4096 context" in session.header(info).plain
    plain = load.SimpleNamespace(name="m", dtype="bf16", context=4096, gpu="GPU", resident=1, streamed=0, storage=None)
    assert "fp8" not in session.header(plain).plain


# -- finding or fetching the model

from trash_panda.cli.chat import load, session  # noqa: E402


def fake_fetch(calls, cached=None):
    """What resolve_model_source does: the folder of a repo from the cache (local_files_only), or a download."""
    def fetch(source, local_files_only=False):
        calls.append((source, local_files_only))
        if local_files_only:
            if cached is None:
                raise OSError("not in the cache")
            return cached
        return models.Path("/downloaded/" + source)
    return fetch


def test_a_folder_is_used_as_it_is(tmp_path):
    assert load.find_or_fetch(tmp_path, lambda q: pytest.fail("asked"), lambda r: pytest.fail("sized")) == tmp_path


def test_a_repo_in_the_cache_is_not_asked_about(tmp_path):
    folder = make_model(tmp_path / "snap")
    calls = []
    found = load.find_or_fetch("a/b", lambda q: pytest.fail("asked"), lambda r: pytest.fail("sized"), fake_fetch(calls, folder))
    assert found == folder and calls == [("a/b", True)]


def test_a_repo_that_is_not_downloaded_asks_with_its_size_and_downloads_on_yes():
    calls, questions = [], []
    found = load.find_or_fetch("a/b", lambda q: questions.append(q) or True, lambda r: 70_200_000_000, fake_fetch(calls))
    assert found == models.Path("/downloaded/a/b") and calls == [("a/b", True), ("a/b", False)]
    assert questions == ["a/b is not downloaded. It is 70.2 GB. Download it?"]


def test_no_downloads_nothing():
    calls = []
    assert load.find_or_fetch("a/b", lambda q: False, lambda r: 1, fake_fetch(calls)) is None
    assert calls == [("a/b", True)]


def test_a_cached_repo_with_no_weights_is_downloaded_after_asking(tmp_path):
    only_config = tmp_path / "snap"
    only_config.mkdir()
    (only_config / "config.json").write_text("{}")
    calls = []
    load.find_or_fetch("a/b", lambda q: True, lambda r: 5, fake_fetch(calls, only_config))
    assert calls == [("a/b", True), ("a/b", False)]


def test_text_that_is_not_a_folder_or_a_repo_and_a_hub_that_cannot_be_read_are_errors():
    with pytest.raises(ValueError, match="not a folder or a Hub repo id"):
        load.find_or_fetch("not a place", lambda q: True, lambda r: 1, fake_fetch([]))

    def offline(repo):
        raise ConnectionError("no network")
    with pytest.raises(OSError, match="could not read a/b"):
        load.find_or_fetch("a/b", lambda q: True, offline, fake_fetch([]))


def test_missing_libraries_stop_the_command_with_the_install_command(monkeypatch):
    import sys

    monkeypatch.undo()                                                  # the real check, not the stand-in of the fixture
    monkeypatch.setitem(sys.modules, "torch", None)                     # an import of torch fails
    with pytest.raises(SystemExit) as stopped:
        load.require_libraries()
    assert "pip install 'dumpsterpanda[chat]'" in str(stopped.value)


# -- the input box

def type_into_box(keys, history=None):
    pytest.importorskip("prompt_toolkit")                              # an extra of its own (chat); the tests of the other extras do not have it
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        pipe.send_text(keys)
        return session.ask(60, history if history is not None else InMemoryHistory(), input=pipe, output=DummyOutput())


def test_enter_sends_what_was_typed():
    assert type_into_box("hello there\r") == "hello there"


def test_ctrl_x_leaves_and_ctrl_d_leaves_only_on_an_empty_line():
    assert type_into_box("hello\x18") is None
    assert type_into_box("\x04") is None
    assert type_into_box("ab\x04\r") == "ab"                             # on a line with text it does not leave


def test_ctrl_c_clears_the_line_and_does_not_leave():
    assert type_into_box("abc\x03xy\r") == "xy"


def test_the_up_key_brings_back_an_earlier_message():
    pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.history import InMemoryHistory

    history = InMemoryHistory()
    assert type_into_box("first\r", history) == "first"
    assert type_into_box("\x1b[A\r", history) == "first"


def test_the_input_box_has_the_width_that_was_asked_for_and_a_space_after_its_border():
    pytest.importorskip("prompt_toolkit")
    import io
    import re

    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output.vt100 import Vt100_Output

    out = io.StringIO()
    with create_pipe_input() as pipe:
        pipe.send_text("hi\r")
        screen = Vt100_Output(out, lambda: Size(rows=30, columns=90), term="xterm")
        session.ask(50, InMemoryHistory(), input=pipe, output=screen)
    drawn = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[=>]", "", out.getvalue())
    top = [line for line in drawn.splitlines() if "╭" in line][0]
    assert top[top.index("╭"):].strip().count("─") == 48 and " ❯ " in drawn


def test_a_sent_message_is_shown_in_a_rounded_box_as_wide_as_the_input():
    from rich.console import Console

    console = Console(record=True, width=200)
    console.print(session.user_box("why do raccoons wash their food?", 40))
    lines = console.export_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("╭") and lines[0].endswith("╮") and lines[2].startswith("╰")
    assert "❯ why do raccoons wash their food?" in lines[1] and {len(l) for l in lines} == {40}
    assert session.box_width(Console(width=200)) == 80 and session.box_width(Console(width=50)) == 50


# -- the session

class FakeTokenizer:
    def __init__(self, template):
        self.chat_template = template

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is False and add_generation_prompt and kwargs == {"enable_thinking": False}
        return "<user>" + messages[0]["content"] + "<assistant>"


def test_a_message_goes_through_the_chat_template_when_there_is_one_and_stays_raw_otherwise():
    assert session.build_prompt(FakeTokenizer("template"), "hi") == ("<user>hi<assistant>", False)
    assert session.build_prompt(FakeTokenizer(None), "hi") == ("hi", True)


def test_the_reply_may_not_be_longer_than_what_is_left_of_the_context():
    assert session.token_budget(100, 4096, 512) == 512
    assert session.token_budget(4000, 4096, 512) == 96
    assert session.token_budget(4096, 4096, 512) == 0 and session.token_budget(5000, 4096, 512) < 0


def test_the_stats_line_gives_tokens_speed_and_time_and_says_when_it_was_stopped():
    assert session.stats_line(session.Reply(41, 25.6)) == "41 tokens · 1.6 tok/s · 26 s"
    assert session.stats_line(session.Reply(1, 2.0, True)) == "1 tokens · 2.0 s · stopped"
    assert session.stats_line(session.Reply(27, 0.5)) == "27 tokens · 54.0 tok/s · 0.5 s"


def test_the_header_shows_the_model_the_context_and_where_the_weights_are():
    info = load.SimpleNamespace(name="Qwen/Qwen3-8B", dtype="bf16", context=4096, gpu="RTX 5070 Ti",
                                resident=6_200_000_000, streamed=10_800_000_000)
    out = session.header(info).plain
    assert "Qwen/Qwen3-8B  ·  bf16  ·  4096 context" in out and "RTX 5070 Ti  ·  6.2 GB resident  ·  10.8 GB streamed" in out


def run_loop(lines, replies):
    from rich.console import Console
    console = Console(record=True, width=200)
    feed, asked = iter(lines), []

    def read():
        return next(feed, None)

    def reply(text):
        asked.append(text)
        return replies.pop(0) if replies else session.Reply(3, 1.0)

    session.run_session(console, read, reply)
    return asked, console.export_text()


def test_each_line_is_answered_and_a_blank_line_is_skipped():
    asked, out = run_loop(["hello", "  ", " how are you "], [])
    assert asked == ["hello", "how are you"] and out.count("3 tokens") == 2


def test_the_loop_ends_on_exit_commands_and_on_the_end_of_the_input():
    assert run_loop(["hi", "/exit", "never"], [])[0] == ["hi"]
    assert run_loop(["/BYE", "never"], [])[0] == []
    assert run_loop([], [])[0] == []


def test_help_prints_the_help_and_a_message_that_was_too_long_prints_no_stats():
    asked, out = run_loop(["/help", "long"], [None])
    assert "Ctrl-C stops a reply" in out and asked == ["long"] and "tokens" not in out


# -- a reply taller than the terminal

def test_a_tall_reply_shows_only_its_last_lines_while_it_streams_and_a_short_one_all_of_them():
    import io
    from rich.console import Console
    from rich.text import Text

    console = Console(file=io.StringIO(), width=40, height=10, force_terminal=False)
    console.print(session.Tail(Text("\n".join(f"line {i}" for i in range(30)))))
    shown = console.file.getvalue()
    assert "line 29" in shown and "line 21" in shown and "line 20" not in shown and shown.count("line") == 9
    console = Console(file=io.StringIO(), width=40, height=10, force_terminal=False)
    console.print(session.Tail(Text("a\nb\nc")))
    assert console.file.getvalue().split() == ["a", "b", "c"]


def test_the_live_area_leaves_the_whole_reply_once_when_it_ends():
    import io
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.padding import Padding

    console = Console(file=io.StringIO(), width=60, height=10, force_terminal=False)
    text = ""
    with Live(console=console, refresh_per_second=8, vertical_overflow="visible", transient=True) as live:
        for i in range(30):
            text += f"line {i}\n\n"
            live.update(session.Tail(Padding(Markdown(text), (0, 0, 0, 3))))
    console.print(Padding(Markdown(text), (0, 0, 0, 3)))
    out = console.file.getvalue()
    assert all(out.count(f"line {i}\n") == 1 or out.count(f"line {i} ") <= 1 for i in range(30))
    assert out.count("line 0") == 1 and out.count("line 29") == 1
