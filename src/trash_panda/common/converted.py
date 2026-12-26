"""A weight file seen through the conversions that a model's library applies to it.

Some libraries do not load a file as it is: `transformers` keeps the experts of a mixture-of-experts layer as two 3-D tensors
(`experts.gate_up_proj`, `experts.down_proj`) while the files on the Hub hold one tensor per expert and projection, so its
loader stacks and concatenates them as it reads. A weight that has to be fused or split like that fills no name that the file
has, so the names cannot be paired (see names.py).

`ConvertedCheckpoint` is a Checkpoint that shows the file the way the model sees it: the keys of the tensors that are
converted are hidden, and the converted weights are listed under the names of the model, with the shape and dtype that the
conversion gives (worked out on meta tensors, so nothing is read for that). Everything that takes a Checkpoint, plan() and
stream_load() in particular, then works as it does for any file. A converted tensor is made when it is read: its sources are
read, the conversion runs, and the sources are dropped, so the peak is one converted weight (its sources and its result).

What a conversion is, and where it comes from, is the library's business (see from_transformers.library_converter()); this
module only needs a `Conversion` for each converted weight. A converted weight is made in memory, so it can wait on the GPU
or in RAM, not on the disk tier (there is no byte range in the file to read it from): stream_load() says so."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List

import torch

from ..offload.checkpoint import Checkpoint, TensorInfo

_DTYPE_STRINGS = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}

Read = Callable[[str], torch.Tensor]


@dataclass
class Conversion:
    """The tensors of the file that one conversion reads and what it makes of them.

    `sources`  the keys of the file that it reads (in the order the library collects them)
    `convert`  `convert(read)` returns {model name: tensor} for everything the conversion makes, reading each source with
               `read(key)`. It is called with a reader of meta tensors to learn the names, shapes and dtypes, and with the
               real reader to make the tensors"""

    sources: List[str]
    convert: Callable[[Read], Dict[str, torch.Tensor]]


class ConvertedCheckpoint(Checkpoint):
    """`base` (a Checkpoint) with the conversions applied: see the top of this module.

    `conversions` is {id: Conversion}. The keys of the sources are not listed; the tensors a conversion makes are listed under
    the names it gives them. `is_converted(key)` says whether a key is one of those."""

    def __init__(self, base: Checkpoint, conversions: Dict[str, Conversion]) -> None:      # Checkpoint.__init__ reads headers: the base's are used
        self.base, self.path, self.files = base, base.path, base.files
        self._stack, self._handles = None, {}
        self.conversions = dict(conversions)
        hidden = {key for c in self.conversions.values() for key in c.sources}
        self._index: Dict[str, TensorInfo] = {k: base.info(k) for k in base.keys() if k not in hidden}
        self._owner: Dict[str, str] = {}                                                    # made tensor name -> conversion id
        self._made: Dict[str, Dict[str, torch.Tensor]] = {}                                 # made, not yet taken
        self._lock = threading.Lock()
        for name, conversion in self.conversions.items():
            for made_name, tensor in conversion.convert(self._meta_reader).items():
                if made_name in self._index:
                    raise ValueError(f"the conversion {name!r} makes {made_name!r}, which the file has under that name already")
                text = _DTYPE_STRINGS.get(tensor.dtype)
                if text is None:
                    raise NotImplementedError(f"the conversion {name!r} makes {made_name!r} in {tensor.dtype}: only float32, "
                                              "float16 and bfloat16 are read")
                self._index[made_name] = TensorInfo(made_name, text, tuple(tensor.shape), base.path, 0, 0)
                self._owner[made_name] = name

    def _meta_reader(self, key: str) -> torch.Tensor:
        info = self.base.info(key)
        return torch.empty(info.shape, dtype=info.torch_dtype, device="meta")

    def is_converted(self, key: str) -> bool:
        """True for a tensor that is made by a conversion: it has no bytes of its own in the file."""
        return key in self._owner

    def get_tensor(self, key: str) -> torch.Tensor:
        owner = self._owner.get(key)
        if owner is None:
            return self.base.get_tensor(key)
        with self._lock:                                  # a block may be loaded by a worker thread while the loader reads the next
            made = self._made.get(owner)
            if made is None:
                made = self._made[owner] = dict(self.conversions[owner].convert(self.base.get_tensor))
            tensor = made.pop(key)
            if not made:
                del self._made[owner]
        return tensor

    def read_tensor(self, key: str) -> torch.Tensor:
        return self.get_tensor(key)

    def read_into(self, key: str, out: torch.Tensor) -> None:
        if key in self._owner:
            raise NotImplementedError(f"{key!r} is made by a conversion: it has no bytes in the file to read into a buffer")
        self.base.read_into(key, out)

    def read(self, keys: Iterable[str]) -> Dict[str, torch.Tensor]:
        return {key: self.get_tensor(key) for key in keys}

    def __enter__(self) -> "ConvertedCheckpoint":
        self.base.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.base.__exit__(*exc)

    @property
    def mapped(self) -> bool:
        return self.base.mapped
