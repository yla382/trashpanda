"""Models that the tests of the diffusers part share."""

import torch
import torch.nn as nn

from ..offload.tiny_model import Tiny


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, 4).float() / 4)), persistent=False)


class Model(nn.Module):
    """Tiny plus a buffer the checkpoint never has (`rotary.inv_freq`) and ids it may not have either, and a `decode` that
    does not go through forward(), as the decode of a VAE does not."""

    def __init__(self):
        super().__init__()
        self.net = Tiny()
        self.rotary = Rotary()
        self.register_buffer("ids", torch.arange(4))

    def forward(self, x):
        return self.net(x) + self.rotary.inv_freq.sum() + self.ids.sum()

    def decode(self, x):
        return self.net(x) * 2 + self.rotary.inv_freq.sum()
