"""Pretrained BEATs encoder with an attentive statistics pooling head."""

import torch
import torch.nn.functional as F
from torch import nn

from .beats import BEATs, BEATsConfig

# number of BEATs patch tokens for a clip length in seconds (16x16 patches of a 128-bin fbank)
NUM_PATCHES = {10: 496, 12: 592}


class AttentiveStatisticsPooling(nn.Module):
    """Attentive statistics pooling over the BEATs features.

    Adapted from ECAPA-TDNN
    (https://github.com/TaoRuijie/ECAPA-TDNN/blob/main/model.py#L96). The patch
    tokens are the channels and the 768 feature dimensions are pooled, so the
    output holds a weighted mean and standard deviation per token.

    Args:
        input_size (int): Clip length in seconds, 10 or 12.
    """

    def __init__(self, input_size):
        super().__init__()
        if input_size not in NUM_PATCHES:
            raise ValueError(f"input_size must be one of {list(NUM_PATCHES)}, got {input_size}")
        self.input_size = NUM_PATCHES[input_size]
        self.num_features = 2 * self.input_size

        self.attention = nn.Sequential(
            nn.Conv1d(self.input_size, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),  # not in ECAPA-TDNN
            nn.Conv1d(256, self.input_size, kernel_size=1),
            nn.Softmax(dim=2),
        )
        self.bn = nn.BatchNorm1d(num_features=self.num_features)

    def forward(self, x):
        """Pool ``x`` of shape ``(B, num_patches, 768)`` to ``(B, 2 * num_patches)``."""
        w = self.attention(x)
        mu = torch.sum(w * x, dim=2)
        sg = torch.sqrt((torch.sum((x**2) * w, dim=2) - mu**2).clamp(min=1e-4))
        return self.bn(torch.cat((mu, sg), dim=1))


class BEATsCustom(nn.Module):
    """BEATs encoder followed by attentive statistics pooling.

    Args:
        path_state_dict (str): Path of the BEATs checkpoint, e.g. ``BEATs_iter3.pt``.
        input_size (int): Clip length in seconds, 10 or 12.
        emb_size (int, optional): Embedding size. A ReLU + linear projection is
            added unless it is ``None`` or equal to the pooled size.
    """

    def __init__(self, path_state_dict, input_size, emb_size=None):
        super().__init__()
        self.path_state_dict = path_state_dict
        self.beats = self.load_beats_model()

        self.asp = AttentiveStatisticsPooling(input_size=input_size)
        self.embedding_asp = self.asp.num_features

        # optional projection to emb_size
        self.emb_size = emb_size
        self.use_projection = emb_size not in (None, self.embedding_asp)
        if self.use_projection:
            self.embedding_output = nn.Sequential(
                nn.ReLU(),
                nn.Linear(in_features=self.embedding_asp, out_features=emb_size),
            )

    def load_beats_model(self):
        """Build BEATs from the checkpoint config and load its pretrained weights."""
        checkpoint = torch.load(self.path_state_dict, map_location="cpu")
        beats = BEATs(BEATsConfig(checkpoint["cfg"]))
        beats.load_state_dict(state_dict=checkpoint["model"])
        return beats

    def forward(self, x):
        """Map waveforms ``(B, n_samples)`` to unit-length embeddings ``(B, emb_size)``."""
        x = self.beats.extract_features(x)[0]
        x = self.asp(x)
        if self.use_projection:
            x = self.embedding_output(x)
        return F.normalize(x)
