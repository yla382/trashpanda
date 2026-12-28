"""Which files of a repo a transformers model needs, and getting the folder of a model from a folder or a repo."""

import pytest

from trash_panda.transformers.source import resolve_model_source, select_model_files


def test_the_configs_tokenizers_and_plain_safetensors_stay_and_everything_else_goes():
    files = ["config.json", "tokenizer.json", "model.safetensors", "pytorch_model.bin", "model.gguf", "README.md", "logo.png",
             "original/consolidated.safetensors", "consolidated.safetensors", ".gitattributes", "LICENSE",
             "pytorch_model.bin.index.json"]
    assert select_model_files(files) == ["config.json", "model.safetensors", "tokenizer.json"]


def test_shards_stay_with_their_index():
    files = ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
             "model.safetensors.index.json"]
    assert select_model_files(files) == sorted(files)


def test_a_variant_picks_its_weights_and_a_repo_without_it_gives_the_plain_ones():
    files = ["config.json", "model.safetensors", "model.fp16.safetensors"]
    assert select_model_files(files, "fp16") == ["config.json", "model.fp16.safetensors"]
    assert select_model_files(files) == ["config.json", "model.safetensors"]
    assert select_model_files(["config.json", "model.safetensors"], "fp16") == ["config.json", "model.safetensors"]


def test_a_sharded_variant_stays_whole():
    files = ["model.fp16-00001-of-00002.safetensors", "model.fp16-00002-of-00002.safetensors",
             "model.safetensors.index.fp16.json", "model.safetensors"]
    assert select_model_files(files, "fp16") == sorted(files[:3])


def test_a_repo_with_only_variants_asks_which():
    with pytest.raises(ValueError, match="variant="):
        select_model_files(["config.json", "model.fp16.safetensors"])


# -- the folder

class Client:
    def __init__(self, files, folder, fail=None):
        self.files, self.folder, self.fail, self.downloaded = files, folder, fail, "never"

    def list_files(self, repo_id, revision, token):
        if self.fail:
            raise self.fail
        return self.files

    def download(self, repo_id, files, revision, token, cache_dir, local_files_only):
        self.downloaded = files
        return str(self.folder)


def test_a_folder_that_exists_is_used_as_it_is(tmp_path):
    assert resolve_model_source(tmp_path) == tmp_path


def test_a_name_that_is_neither_a_folder_nor_a_repo_id_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not a folder or a repo id"):
        resolve_model_source(tmp_path / "nowhere" / "deeper" / "x")
    with pytest.raises(ValueError, match="not a folder"):
        resolve_model_source("owner/name", hub=False)


def test_a_repo_id_fetches_the_selected_files_only(tmp_path, capsys):
    client = Client(["config.json", "model.safetensors", "pytorch_model.bin"], tmp_path)
    assert resolve_model_source("owner/name", client=client) == tmp_path
    assert client.downloaded == ["config.json", "model.safetensors"]
    assert "fetching 2 files of owner/name" in capsys.readouterr().out


def test_local_files_only_takes_the_whole_snapshot_that_is_in_the_cache(tmp_path):
    client = Client([], tmp_path)
    resolve_model_source("owner/name", client=client, local_files_only=True)
    assert client.downloaded is None


class CachedClient(Client):
    def __init__(self, files, folder, cached):
        super().__init__(files, folder)
        self.cached = cached

    def cached_files(self, repo_id, revision, cache_dir):
        return self.cached


def test_local_files_only_asks_for_the_files_that_are_fetched_not_the_whole_list_of_the_repo(tmp_path):
    cached = ["config.json", "model.safetensors", "pytorch_model.bin", "README.md", ".gitattributes"]
    client = CachedClient([], tmp_path, cached)
    resolve_model_source("owner/name", client=client, local_files_only=True)
    assert client.downloaded == ["config.json", "model.safetensors"]


def test_local_files_only_without_a_list_in_the_cache_takes_the_snapshot_as_it_is(tmp_path):
    client = CachedClient([], tmp_path, None)
    resolve_model_source("owner/name", client=client, local_files_only=True)
    assert client.downloaded is None


def test_the_hub_client_reads_the_file_list_that_a_fetch_left_in_the_cache(tmp_path):
    pytest.importorskip("huggingface_hub", minversion="2.5.0")
    import json
    from trash_panda.common.hub import _HubClient

    commit = "0123456789abcdef0123456789abcdef01234567"
    root = tmp_path / "models--owner--name"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(commit)
    (root / "trees").mkdir()
    files = {name: {"size": 1, "blob_id": "a" * 40} for name in ("config.json", "README.md")}
    (root / "trees" / f"{commit}.json").write_text(json.dumps({"format_version": 1, "files": files}))
    assert sorted(_HubClient().cached_files("owner/name", None, tmp_path)) == ["README.md", "config.json"]
    assert _HubClient().cached_files("owner/other", None, tmp_path) is None


def test_a_failure_of_the_hub_is_an_oserror_that_says_how_to_use_a_folder(tmp_path):
    with pytest.raises(OSError, match="hub=False"):
        resolve_model_source("owner/name", client=Client([], tmp_path, fail=RuntimeError("offline")))


def test_only_variants_in_the_repo_is_not_hidden_as_an_oserror(tmp_path):
    with pytest.raises(ValueError, match="variant="):
        resolve_model_source("owner/name", client=Client(["model.fp16.safetensors"], tmp_path))
