"""TrashPandaModel with real transformers: tiny models saved to a folder and loaded back. Skipped where transformers is not
installed (the same checks with a stand-in are in test_model.py and always run)."""

import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import AutoModelForCausalLM, CLIPTextConfig, CLIPTextModel, LlamaConfig, LlamaForCausalLM  # noqa: E402

from trash_panda.offload.hardware import Hardware  # noqa: E402
from trash_panda.transformers import TrashPandaModel  # noqa: E402
from trash_panda.common.from_transformers import library_renames  # noqa: E402

HARDWARE = Hardware(vram_total=0, vram_free=0, ram_total=16 * 10 ** 9, ram_available=10 ** 10)
CPU = dict(compute_dtype="fp32", device="cpu", hardware=HARDWARE, min_free_ram=0, max_vram="1GB", max_ram="1GB",
           resident_blocks=1)


@pytest.fixture
def llama(tmp_path):
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=4, max_position_embeddings=64, tie_word_embeddings=True)
    LlamaForCausalLM(config).eval().save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture
def clip(tmp_path):
    torch.manual_seed(0)
    config = CLIPTextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=4, max_position_embeddings=16, projection_dim=16)
    CLIPTextModel(config).eval().save_pretrained(tmp_path)
    return tmp_path


def test_a_language_model_gives_the_logits_of_the_normal_load(llama):
    ids = torch.tensor([[1, 5, 9, 3]])
    expected = LlamaForCausalLM.from_pretrained(llama).eval()(ids).logits
    model = TrashPandaModel.from_pretrained(LlamaForCausalLM, llama, **CPU)
    assert isinstance(model, LlamaForCausalLM) and model.dtype == torch.float32
    assert torch.allclose(model(ids).logits, expected, atol=1e-4)
    assert model.lm_head.weight is model.model.embed_tokens.weight                      # the tie is back
    model.trash_panda.release()


def test_generate_gives_the_tokens_of_the_normal_load(llama):
    ids = torch.tensor([[1, 5, 9, 3]])
    expected = LlamaForCausalLM.from_pretrained(llama).eval().generate(ids, max_new_tokens=5, do_sample=False, pad_token_id=0)
    model = TrashPandaModel.from_pretrained(LlamaForCausalLM, llama, **CPU)
    assert torch.equal(model.generate(ids, max_new_tokens=5, do_sample=False, pad_token_id=0), expected)
    model.trash_panda.release()


def test_an_auto_class_builds_the_model_class_of_the_config(llama):
    model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, llama, **CPU)
    assert type(model).__name__ == "LlamaForCausalLM"
    model.trash_panda.release()


def test_the_buffers_of_the_model_are_real_after_the_load(llama):
    model = TrashPandaModel.from_pretrained(LlamaForCausalLM, llama, **CPU)
    assert [n for n, b in model.named_buffers() if b.is_meta] == []
    reference = LlamaForCausalLM.from_pretrained(llama)
    assert torch.allclose(model.model.rotary_emb.inv_freq, reference.model.rotary_emb.inv_freq)
    model.trash_panda.release()


def _with_old_prefix(folder):
    """Rewrite the weights of a CLIP text model as an older transformers saved them, under `text_model.`."""
    path = folder / "model.safetensors"
    state = load_file(str(path))
    save_file({"text_model." + k if not k.startswith("text_projection") else k: v for k, v in state.items()}, str(path))


def test_the_rules_of_transformers_rename_the_old_prefix_of_a_clip_text_model(clip):
    _with_old_prefix(clip)
    keys = list(load_file(str(clip / "model.safetensors")))
    config = CLIPTextModel.config_class.from_pretrained(str(clip))
    with torch.device("meta"):
        model = CLIPTextModel(config)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                         # the library's functions must work as called
        renamed, converted = library_renames(model, keys)
    assert converted == {} and renamed and all(k.startswith("text_model.") for k in renamed)
    assert all(new == key[len("text_model."):] for key, new in renamed.items())


def test_a_clip_text_model_saved_with_the_old_prefix_gives_the_output_of_the_normal_load(clip):
    ids = torch.tensor([[1, 5, 9, 3]])
    expected = CLIPTextModel.from_pretrained(clip).eval()(ids).last_hidden_state
    _with_old_prefix(clip)
    model = TrashPandaModel.from_pretrained(CLIPTextModel, clip, **CPU)
    assert model.trash_panda.pairing.renamed
    assert torch.allclose(model(ids).last_hidden_state, expected, atol=1e-4)
    model.trash_panda.release()
