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


def test_saving_none_puts_the_cache_back_and_a_broken_file_is_ignored(tmp_path):
    settings.save_model_dir(tmp_path / "saved")
    settings.save_model_dir(None)
    assert not settings.settings_file().exists() and settings.model_dir() == tmp_path / "hf"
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

def chat(*args, answers=""):
    result = CliRunner().invoke(app, ["chat", *map(str, args)], input=answers)
    return result, " ".join(plain(result.output).split())


def test_choosing_a_model_by_number_prints_its_folder(tmp_path):
    snap = make_cached(tmp_path / "cache", "Qwen/Qwen3-8B")
    make_model(tmp_path / "cache" / "plain")
    result, out = chat("--models-dir", tmp_path / "cache", answers="2\n")      # plain, Qwen/Qwen3-8B: by name, ignoring case
    assert result.exit_code == 0 and "Models in" in out and "Qwen/Qwen3-8B" in out and "plain" in out
    assert f"Chosen: {snap}" in out


def test_the_default_folder_is_the_cache_and_it_says_so(isolated):
    make_cached(isolated / "hf", "a/b")
    result, out = chat(answers="q\n")
    assert "(Hugging Face cache)" in out and "a/b" in out and "Chosen" not in out and result.exit_code == 0


def test_an_empty_folder_says_so_and_other_takes_what_is_typed(tmp_path):
    result, out = chat("--models-dir", tmp_path, answers="o\nQwen/Qwen3-4B\n")
    assert "No models found in this folder." in out and "Chosen: Qwen/Qwen3-4B" in out


def test_a_model_given_on_the_command_line_skips_the_list():
    result, out = chat("some/model")
    assert "Chosen: some/model" in out and "Models in" not in out


def test_a_wrong_answer_is_asked_again(tmp_path):
    make_model(tmp_path / "m")
    result, out = chat("--models-dir", tmp_path, answers="7\nhello\n1\n")
    assert out.count("Type a number") == 2 and "Chosen:" in out


def test_e_saves_a_new_folder_and_the_list_shows_its_models(tmp_path):
    make_model(tmp_path / "mine" / "llama")
    result, out = chat(answers=f"e\n{tmp_path / 'mine'}\n1\n")
    assert f"Models in {tmp_path / 'mine'}" in out and "Chosen:" in out
    assert settings.model_dir() == tmp_path / "mine"


def test_e_with_cache_puts_the_cache_back_and_a_missing_folder_changes_nothing(tmp_path):
    settings.save_model_dir(tmp_path)
    result, out = chat(answers=f"e\n{tmp_path / 'missing'}\nq\n")
    assert "is not a folder; nothing changed." in out and settings.model_dir() == tmp_path
    chat(answers="e\ncache\nq\n")
    assert settings.saved_model_dir() is None


def test_the_banner_is_printed_and_the_help_lists_the_command():
    result, out = chat("some/model")
    assert "run models bigger than your GPU" in out
    assert "chat" in " ".join(plain(CliRunner().invoke(app, ["--help"]).output).split())
