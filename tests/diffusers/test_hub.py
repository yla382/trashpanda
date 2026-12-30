"""A pipeline from a folder or from the Hugging Face Hub: which files are fetched, and how the source is told apart."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers import hub  # noqa: E402
from trash_panda.diffusers.hub import is_repo_id, resolve_source, select_files  # noqa: E402

# A repo laid out as the large ones are: a monolithic checkpoint at the top, pictures and notes, and in each component
# folder the plain weights, an fp16 variant and, for the T5, shards of both.
REPO = [
    ".gitattributes", "README.md", "LICENSE.md", "model_index.json", "sd3_medium.safetensors",
    "sd3_medium_incl_clips.safetensors", "images/hero.png",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json", "text_encoder/model.safetensors", "text_encoder/model.fp16.safetensors",
    "text_encoder_3/config.json", "text_encoder_3/model.safetensors.index.json",
    "text_encoder_3/model-00001-of-00002.safetensors", "text_encoder_3/model-00002-of-00002.safetensors",
    "text_encoder_3/model.safetensors.index.fp16.json",
    "text_encoder_3/model.fp16-00001-of-00002.safetensors", "text_encoder_3/model.fp16-00002-of-00002.safetensors",
    "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer_3/spiece.model", "tokenizer_3/tokenizer.json",
    "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors",
    "transformer/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.bin",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
SMALL = [   # what is always fetched: the small files of the components
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "text_encoder_3/config.json",
    "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer_3/spiece.model", "tokenizer_3/tokenizer.json",
    "transformer/config.json", "vae/config.json"]


# -- repo ids

@pytest.mark.parametrize("text", ["stabilityai/stable-diffusion-3-medium-diffusers", "a/b", "user_1/model_v1.5-x",
                                  "black-forest-labs/FLUX.1-dev"])
def test_these_have_the_form_of_a_repo_id(text):
    assert is_repo_id(text)


@pytest.mark.parametrize("text", ["name", "a/b/c", "/abs/path", "./rel/path", "../up/x", "a/", "/b", "a b/c", "C:/models/x",
                                  "-a/b", "a/.hidden", "", "owner/na me"])
def test_these_do_not(text):
    assert not is_repo_id(text)


# -- which files are fetched

def test_without_a_variant_the_plain_weights_and_the_small_files_are_chosen():
    chosen = select_files(REPO)
    assert chosen == sorted(SMALL + [
        "text_encoder/model.safetensors", "transformer/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors", "text_encoder_3/model.safetensors.index.json",
        "text_encoder_3/model-00001-of-00002.safetensors", "text_encoder_3/model-00002-of-00002.safetensors"])


def test_a_variant_chooses_its_weights_instead_of_the_plain_ones_and_its_shards_with_its_index():
    chosen = select_files(REPO, "fp16")
    assert chosen == sorted(SMALL + [
        "text_encoder/model.fp16.safetensors", "transformer/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder_3/model.safetensors.index.fp16.json",
        "text_encoder_3/model.fp16-00001-of-00002.safetensors", "text_encoder_3/model.fp16-00002-of-00002.safetensors"])


def test_a_folder_without_the_variant_keeps_its_plain_weights():
    files = ["a/config.json", "a/model.safetensors", "b/config.json", "b/model.safetensors", "b/model.fp16.safetensors"]
    assert select_files(files, "fp16") == ["a/config.json", "a/model.safetensors", "b/config.json", "b/model.fp16.safetensors"]


def test_the_single_file_checkpoints_at_the_top_of_the_repo_are_left_out():
    assert select_files(["model_index.json", "all_in_one.safetensors", "all_in_one.ckpt", "unet/config.json"]) == [
        "model_index.json", "unet/config.json"]


def test_weights_of_other_formats_go_when_the_folder_has_safetensors():
    files = ["vae/config.json", "vae/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.bin",
             "vae/diffusion_pytorch_model.fp16.bin", "vae/diffusion_pytorch_model.bin.index.json", "vae/flax_model.msgpack",
             "vae/model.onnx"]
    assert select_files(files) == ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]


def test_a_folder_with_no_safetensors_keeps_the_weights_it_has_because_diffusers_loads_those():
    files = ["safety_checker/config.json", "safety_checker/pytorch_model.bin"]
    assert select_files(files) == files


def test_an_unusual_file_name_is_a_plain_weight_file():
    files = ["clip/config.json", "clip/open_clip_model.safetensors"]
    assert select_files(files) == files
    assert select_files(files, "fp16") == files                           # no variant of it: its plain weights


def test_pictures_notes_hidden_files_and_licenses_are_never_fetched():
    files = ["README.md", "LICENSE", "LICENSE.md", ".gitattributes", "images/a.png", "images/b.JPG", "demo.mp4",
             "model_index.json", "tokenizer/merges.txt"]
    assert select_files(files) == ["model_index.json", "tokenizer/merges.txt"]


def test_a_folder_with_only_variants_and_no_variant_asked_for_says_which_to_pass():
    files = ["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "unet/diffusion_pytorch_model.ema.safetensors"]
    with pytest.raises(ValueError, match=r"unet/ has only the variants \['ema', 'fp16'\].*variant="):
        select_files(files)
    assert select_files(files, "ema") == ["unet/config.json", "unet/diffusion_pytorch_model.ema.safetensors"]


def test_the_list_has_no_repeats_and_is_sorted():
    chosen = select_files(REPO + REPO)
    assert chosen == sorted(set(chosen))


# -- the source: a folder or a repo id

class FakeHub:
    """Stands in for the Hub: lists `files` and 'downloads' to `folder`, remembering what it was asked."""

    def __init__(self, files, folder):
        self.files, self.folder, self.calls = files, folder, []

    def list_files(self, repo_id, revision, token):
        self.calls.append(("list", repo_id, revision, token))
        return list(self.files)

    def download(self, repo_id, files, revision, token, cache_dir, local_files_only):
        self.calls.append(("download", repo_id, files, revision, token, cache_dir, local_files_only))
        return str(self.folder)


def test_a_folder_is_used_as_it_is_and_the_hub_is_not_asked(tmp_path):
    client = FakeHub(REPO, tmp_path)
    assert resolve_source(tmp_path, client=client) == tmp_path
    assert resolve_source(str(tmp_path), client=client) == tmp_path
    assert client.calls == []


def test_a_repo_id_is_listed_filtered_and_downloaded(tmp_path, capsys):
    client = FakeHub(REPO, tmp_path / "snapshot")
    found = resolve_source("owner/pipe", variant="fp16", revision="main", token="secret", cache_dir=tmp_path / "cache",
                           client=client)
    assert found == tmp_path / "snapshot"
    assert client.calls[0] == ("list", "owner/pipe", "main", "secret")
    kind, repo, files, revision, token, cache_dir, offline = client.calls[1]
    assert (kind, repo, revision, token, cache_dir, offline) == ("download", "owner/pipe", "main", "secret", tmp_path / "cache", False)
    assert files == select_files(REPO, "fp16")
    assert f"fetching {len(files)} files of owner/pipe" in capsys.readouterr().out


def test_a_folder_wins_over_a_repo_id_of_the_same_form_unless_hub_is_true(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "owner" / "name").mkdir(parents=True)
    client = FakeHub(REPO, tmp_path / "snapshot")
    assert resolve_source("owner/name", client=client).as_posix() == "owner/name" and client.calls == []
    assert resolve_source("owner/name", hub=True, client=client) == tmp_path / "snapshot" and client.calls


def test_hub_false_means_a_folder_and_nothing_else(tmp_path):
    client = FakeHub(REPO, tmp_path)
    with pytest.raises(ValueError, match="not a folder"):
        resolve_source("owner/pipe", hub=False, client=client)
    assert client.calls == []


def test_something_that_is_neither_gives_an_error_that_says_what_was_expected(tmp_path):
    with pytest.raises(ValueError, match="neither|is not a folder or a repo id"):
        resolve_source(tmp_path / "missing" / "deep" / "path", client=FakeHub(REPO, tmp_path))
    with pytest.raises(ValueError, match="is not a repo id of the form owner/name"):
        resolve_source("just-a-name", hub=True, client=FakeHub(REPO, tmp_path))


def test_local_files_only_does_not_go_online_and_takes_the_cached_snapshot_whole(tmp_path):
    client = FakeHub(REPO, tmp_path)
    resolve_source("owner/pipe", local_files_only=True, client=client)
    assert [call[0] for call in client.calls] == ["download"]
    assert client.calls[0][2] is None and client.calls[0][6] is True


def test_a_failure_of_the_hub_is_an_error_that_suggests_a_mistyped_folder(tmp_path):
    class Broken(FakeHub):
        def list_files(self, repo_id, revision, token):
            raise RuntimeError("404 not found")

    with pytest.raises(OSError, match=r"could not get models/sd3 from the Hugging Face Hub: 404 not found.*hub=False"):
        resolve_source("models/sd3", client=Broken(REPO, tmp_path))


def test_a_folder_with_only_variants_is_still_a_value_error_not_a_hub_error(tmp_path):
    files = ["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]
    with pytest.raises(ValueError, match="only the variants"):
        resolve_source("owner/pipe", client=FakeHub(files, tmp_path))


def test_the_hub_needs_huggingface_hub_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)                  # makes `import huggingface_hub` fail
    with pytest.raises(ImportError, match="pip install huggingface_hub"):
        resolve_source("owner/pipe")
    assert resolve_source(tmp_path) == tmp_path                                  # a folder does not need it


def test_the_default_client_hands_the_hub_the_escaped_file_names(monkeypatch):
    seen = {}
    fake = type(sys)("huggingface_hub")
    fake.snapshot_download = lambda repo_id, **kw: seen.update(repo_id=repo_id, **kw) or "/cache/snap"
    fake.HfApi = lambda token=None: type("Api", (), {"list_repo_files": staticmethod(lambda repo, revision=None: ["a[1].json"])})()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert hub._HubClient().list_files("o/p", None, None) == ["a[1].json"]
    assert hub._HubClient().download("o/p", ["a[1].json"], "main", None, None, False) == "/cache/snap"
    assert seen["allow_patterns"] == ["a[[]1].json"] and seen["revision"] == "main" and seen["local_files_only"] is False


# -- a repo that holds one model (a ControlNet), and the models of staged=

from trash_panda.diffusers.hub import resolve_model, resolve_staged, select_model_files  # noqa: E402

NET = ["README.md", ".gitattributes", "config.json", "diffusion_pytorch_model.safetensors",
       "diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.bin", "images/a.png", "sub/config.json"]


def test_a_model_repo_keeps_its_config_and_the_plain_weights_at_the_top():
    assert select_model_files(NET) == ["config.json", "diffusion_pytorch_model.safetensors"]


def test_a_model_repo_with_a_variant_takes_its_weights_and_falls_back_to_plain():
    assert select_model_files(NET, "fp16") == ["config.json", "diffusion_pytorch_model.fp16.safetensors"]
    assert select_model_files(NET, "ema") == ["config.json", "diffusion_pytorch_model.safetensors"]


def test_a_model_repo_with_shards_takes_the_shards_and_their_index():
    files = ["config.json", "diffusion_pytorch_model.safetensors.index.json",
             "diffusion_pytorch_model-00001-of-00002.safetensors", "diffusion_pytorch_model-00002-of-00002.safetensors"]
    assert select_model_files(files) == sorted(files)


def test_a_model_repo_with_only_variants_says_which_to_pass():
    files = ["config.json", "diffusion_pytorch_model.fp16.safetensors"]
    with pytest.raises(ValueError, match=r"the repo has only the variants \['fp16'\].*variant="):
        select_model_files(files)


def test_select_files_is_as_before_for_a_pipeline_repo_after_the_split():
    assert select_files(["model_index.json", "all.safetensors", "unet/config.json", "unet/diffusion_pytorch_model.safetensors"]) == [
        "model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors"]


def test_resolve_model_fetches_only_the_files_of_the_model(tmp_path):
    client = FakeHub(NET, tmp_path / "snap")
    assert resolve_model("owner/net", variant="fp16", client=client) == tmp_path / "snap"
    assert client.calls[1][2] == ["config.json", "diffusion_pytorch_model.fp16.safetensors"]


def test_staged_folders_and_repo_ids_are_resolved_in_the_shape_given(tmp_path):
    folder = tmp_path / "canny"
    folder.mkdir()
    client = FakeHub(NET, tmp_path / "snap")
    out = resolve_staged({"controlnet": ["owner/depth", folder], "other": "owner/x", "plain": folder}, client=client)
    assert out == {"controlnet": [tmp_path / "snap", folder], "other": tmp_path / "snap", "plain": folder}
    assert [c[0] for c in client.calls] == ["list", "download", "list", "download"]


def test_a_mapping_has_its_own_revision_and_hub_while_the_pipelines_do_not_reach_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "owner" / "net").mkdir(parents=True)
    client = FakeHub(NET, tmp_path / "snap")
    out = resolve_staged({"controlnet": [{"source": "owner/net", "revision": "refs/pr/3", "hub": True, "token": "mine"},
                                         "owner/net"]}, token="shared", client=client)
    assert out["controlnet"] == [tmp_path / "snap", Path("owner/net")]          # a folder wins unless hub is True
    assert client.calls[0] == ("list", "owner/net", "refs/pr/3", "mine")
    assert len(client.calls) == 2


def test_the_shared_arguments_fill_what_a_mapping_leaves_out(tmp_path):
    client = FakeHub(NET, tmp_path / "snap")
    resolve_staged({"controlnet": {"source": "owner/net"}}, variant="fp16", token="shared", cache_dir=tmp_path / "c",
                   local_files_only=False, client=client)
    assert client.calls[0] == ("list", "owner/net", None, "shared")             # no revision: not the pipeline's
    assert client.calls[1][2] == ["config.json", "diffusion_pytorch_model.fp16.safetensors"]
    assert client.calls[1][5] == tmp_path / "c"


def test_offline_staged_models_read_the_cache_and_do_not_list(tmp_path):
    client = FakeHub(NET, tmp_path / "snap")
    resolve_staged({"controlnet": "owner/net"}, local_files_only=True, client=client)
    assert [c[0] for c in client.calls] == ["download"] and client.calls[0][6] is True


def test_a_mapping_with_an_unknown_key_or_no_source_is_refused(tmp_path):
    client = FakeHub(NET, tmp_path)
    with pytest.raises(ValueError, match=r"staged 'controlnet': \['rev'\] are not keys"):
        resolve_staged({"controlnet": {"source": "o/n", "rev": "x"}}, client=client)
    with pytest.raises(ValueError, match="needs a 'source'"):
        resolve_staged({"controlnet": {"revision": "x"}}, client=client)
    assert client.calls == []


def test_an_error_names_the_staged_model(tmp_path):
    with pytest.raises(ValueError, match=r"staged 'controlnet_1': .*is not a folder or a repo id"):
        resolve_staged({"controlnet": ["owner/net", tmp_path / "missing" / "a" / "b"]}, client=FakeHub(NET, tmp_path))
    class Broken(FakeHub):
        def list_files(self, repo_id, revision, token):
            raise RuntimeError("404")
    with pytest.raises(OSError, match=r"staged 'controlnet': could not get owner/net"):
        resolve_staged({"controlnet": "owner/net"}, client=Broken(NET, tmp_path))
