"""A file whose layers the model's library fuses (the per-expert tensors of a mixture-of-experts model) is read through the
library's converters: the keys of the sources are hidden, the converted weights have the names of the model, and the tensors are
made when they are read. The library is a stand-in with the few names of transformers that trash-panda uses."""

import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trash_panda.common.converted import Conversion, ConvertedCheckpoint  # noqa: E402
from trash_panda.common.from_transformers import library_converter, library_renames  # noqa: E402
from trash_panda.common.names import NameMismatch, pair_model  # noqa: E402
from trash_panda.common.prepare import prepare_model  # noqa: E402
from trash_panda.offload import Checkpoint, Plan, install_offload, plan, stream_load  # noqa: E402
from trash_panda.offload.hardware import Hardware  # noqa: E402

N, E, D, I = 3, 4, 8, 6
ALL = [f"blocks.{i}." for i in range(N)]


# -- the stand-in for transformers: a converter that stacks the experts of each projection and joins gate and up
class MergeModulelist:
    pass


class Concatenate:
    pass


class Transpose:
    pass


class FakeRenaming:
    pass


class FakeConverter:
    def __init__(self, source_patterns, target_patterns, operations):
        self.source_patterns, self.target_patterns, self.operations = source_patterns, target_patterns, operations
        self.collected = {}

    def add_tensor(self, target_key, source_key, source_pattern, future):
        self.collected.setdefault(source_pattern, []).append(future)

    def convert(self, layer_name, model=None, config=None):
        parts = [torch.stack([read() for read in self.collected[p]]) for p in self.source_patterns]     # one stack per projection
        return {layer_name: torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]}


def natural(key):
    return [(0, int(part)) if part.isdigit() else (1, part) for part in key.split(".")]


def rename_source_key(key, renamings, converters, prefix, meta):
    for converter in converters:
        for pattern in converter.source_patterns:
            found = re.search(re.escape(pattern).replace(r"\*", r"\d+"), key)
            if found:
                return key[: found.start()] + converter.target_patterns[0] + key[found.end():], pattern
    return key, None


def library(op=MergeModulelist):
    mapping = [FakeConverter(["experts.*.gate.weight", "experts.*.up.weight"], ["experts.gate_up"], [op(), Concatenate()]),
               FakeConverter(["experts.*.down.weight"], ["experts.down"], [MergeModulelist()])]
    return SimpleNamespace(get_model_conversion_mapping=lambda model: mapping, WeightConverter=FakeConverter,
                           WeightRenaming=FakeRenaming, rename_source_key=rename_source_key, dot_natural_key=natural)


# -- a small mixture-of-experts model that keeps its experts fused
class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up = nn.Parameter(torch.zeros(E, 2 * I, D))
        self.down = nn.Parameter(torch.zeros(E, D, I))

    def forward(self, x):
        gate, up = torch.einsum("nd,eid->nei", x, self.gate_up).chunk(2, dim=-1)
        return torch.einsum("nei,edi->nd", torch.relu(gate) * up, self.down)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.experts = Experts()

    def forward(self, x):
        return x + self.experts(self.norm(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(D, D)
        self.blocks = nn.ModuleList(Block() for _ in range(N))
        self.head = nn.Linear(D, 4, bias=False)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def hub_layout(model):
    """The state dict of `model` as a file on the Hub holds it: one tensor per expert and projection."""
    out = {}
    for name, value in model.state_dict().items():
        if name.endswith("experts.gate_up"):
            base = name[: -len("gate_up")]
            for e in range(E):
                out[f"{base}{e}.gate.weight"] = value[e, :I].clone()
                out[f"{base}{e}.up.weight"] = value[e, I:].clone()
        elif name.endswith("experts.down"):
            for e in range(E):
                out[f"{name[: -len('down')]}{e}.down.weight"] = value[e].clone()
        else:
            out[name] = value.clone()
    return out


def empty():
    with torch.device("meta"):
        return Net().eval()


@pytest.fixture
def files(tmp_path):
    torch.manual_seed(0)
    ref = Net().eval()
    for p in ref.parameters():
        p.data.normal_()
    path = tmp_path / "net.safetensors"
    save_file(hub_layout(ref), str(path))
    return ref, path


def converted(path, lib=None):
    return library_converter(empty(), Checkpoint(path), library=lib or library())


def test_the_keys_are_the_names_of_the_model_and_the_tensors_are_made_from_the_sources(files):
    ref, path = files
    ck = converted(path)
    expected = set(ref.state_dict())
    assert set(ck.keys()) == expected                                    # no `experts.0.gate.weight` key is listed
    assert "blocks.0.experts.0.gate.weight" not in ck and len(ck) == len(expected)
    assert ck.info("blocks.1.experts.gate_up").shape == (E, 2 * I, D) and ck.info("blocks.1.experts.gate_up").dtype == "F32"
    assert ck.is_converted("blocks.1.experts.down") and not ck.is_converted("blocks.1.norm.weight")
    for name, value in ref.state_dict().items():
        assert torch.equal(ck.get_tensor(name), value), name
    assert ck.total_bytes() == sum(v.numel() * 4 for v in ref.state_dict().values())
    with pytest.raises(NotImplementedError, match="no bytes in the file"):
        ck.read_into("blocks.0.experts.down", torch.empty(1, dtype=torch.uint8))


def test_nothing_is_read_for_the_names_and_a_weight_reads_only_its_own_sources(files):
    _ref, path = files
    reads = []
    base = Checkpoint(path)
    original = base.get_tensor
    base.get_tensor = lambda key: (reads.append(key), original(key))[1]
    ck = library_converter(empty(), base, library=library())
    assert reads == []                                                   # shapes and dtypes came from meta tensors
    ck.get_tensor("blocks.2.experts.gate_up")
    assert len(reads) == 2 * E and all(k.startswith("blocks.2.experts.") for k in reads)
    ck.get_tensor("blocks.2.experts.down")
    assert len(reads) == 3 * E
    ck.get_tensor("blocks.2.experts.down")                               # a second request makes it again; nothing is kept
    assert len(reads) == 4 * E


def test_the_experts_are_collected_in_the_natural_order(tmp_path):
    values = {f"blocks.0.experts.{e}.down.weight": torch.full((D, I), float(e)) for e in (2, 10, 1, 0)}
    save_file(values, str(tmp_path / "a.safetensors"))
    mapping = [FakeConverter(["experts.*.down.weight"], ["experts.down"], [MergeModulelist()])]
    lib = SimpleNamespace(get_model_conversion_mapping=lambda m: mapping, WeightConverter=FakeConverter,
                          WeightRenaming=FakeRenaming, rename_source_key=rename_source_key, dot_natural_key=natural)

    class One(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Module()])
            self.blocks[0].experts = nn.Module()
            self.blocks[0].experts.down = nn.Parameter(torch.zeros(4, D, I))

    with torch.device("meta"):
        model = One()
    ck = library_converter(model, Checkpoint(tmp_path / "a.safetensors"), library=lib)
    assert ck.get_tensor("blocks.0.experts.down")[:, 0, 0].tolist() == [0.0, 1.0, 2.0, 10.0]


def test_the_converter_is_used_only_when_the_library_reports_a_conversion(files):
    _ref, path = files
    lib = library()
    pairing = pair_model(empty(), path, renamer=lambda m, k: library_renames(m, k, library=lib),
                         converter=lambda m, ck: library_converter(m, ck, library=lib))
    assert isinstance(pairing.checkpoint, ConvertedCheckpoint) and pairing.key_map() is None
    assert len(pairing.names) == len(pairing.checkpoint) and not pairing.unused
    with pytest.raises(NameMismatch, match="need a conversion"):
        pair_model(empty(), path, renamer=lambda m, k: library_renames(m, k, library=lib))      # no converter: refused, as before


@pytest.mark.parametrize("tiers", [pytest.param(dict(resident=ALL), id="resident"),
                                   pytest.param(dict(streamed=ALL), id="streamed"),
                                   pytest.param(dict(resident=ALL[:1], streamed=ALL[1:]), id="mixed")])
def test_prepare_and_stream_load_fill_the_fused_weights_on_every_tier(files, tiers):
    ref, path = files
    lib = library()
    model = empty()
    prepared = prepare_model(model, path, device=torch.device("cpu"), dtype=torch.float32,
                             renamer=lambda m, k: library_renames(m, k, library=lib),
                             converter=lambda m, ck: library_converter(m, ck, library=lib))
    assert isinstance(prepared.path, ConvertedCheckpoint)
    stream_load(model, prepared.path, plan=Plan.manual(compute_dtype="fp32", **tiers), key_map=prepared.key_map,
                skip_prefixes=prepared.kept, device="cpu")
    handle = install_offload(model)
    x = torch.randn(5, D)
    for _ in range(2):
        assert torch.allclose(model(x), ref(x), atol=1e-5)
    handle.remove()


def test_the_disk_tier_cannot_hold_a_converted_weight(files):
    _ref, path = files
    with pytest.raises(NotImplementedError, match="not on the disk tier"):
        stream_load(empty(), converted(path), plan=Plan.manual(compute_dtype="fp32", disk=ALL), device="cpu")


def test_the_planner_sees_the_fused_weights_and_not_one_block_per_expert(files):
    ref, path = files
    hardware = Hardware(vram_total=0, vram_free=0, ram_total=1 << 30, ram_available=1 << 30)
    p = plan(empty(), converted(path), compute_dtype="fp32", hardware=hardware, headroom_vram=0, min_free_ram=0, lookahead=0)
    assert [b.prefix for b in p.blocks] == ALL
    block_bytes = sum(v.numel() * 4 for k, v in ref.state_dict().items() if k.startswith("blocks.0."))
    assert all(b.stored_bytes == block_bytes for b in p.blocks)


def test_a_conversion_that_is_not_applied_and_sources_that_are_not_plain_floats_are_refused(files, tmp_path):
    _ref, path = files
    with pytest.raises(NotImplementedError, match="Transpose"):
        converted(path, library(op=Transpose))
    values = hub_layout(Net())
    values["blocks.0.experts.0.gate.weight_scale"] = torch.ones(1)
    save_file(values, str(tmp_path / "scaled.safetensors"))
    with pytest.raises(NotImplementedError, match="with a scale"):
        converted(tmp_path / "scaled.safetensors")
    values = {k: (v.to(torch.float8_e4m3fn) if "experts.0.up" in k else v) for k, v in hub_layout(Net()).items()}
    save_file(values, str(tmp_path / "fp8.safetensors"))
    with pytest.raises(NotImplementedError, match="F8_E4M3"):
        converted(tmp_path / "fp8.safetensors")


def test_a_conversion_cannot_make_a_name_that_the_file_has(files):
    _ref, path = files
    base = Checkpoint(path)
    clash = Conversion(["blocks.0.experts.0.down.weight"], lambda read: {"blocks.0.norm.weight": read("blocks.0.experts.0.down.weight")})
    with pytest.raises(ValueError, match="has under that name already"):
        ConvertedCheckpoint(base, {"x": clash})
