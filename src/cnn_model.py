"""Small paired 1D CNN with explicit central and global context."""
import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 201
CENTER = 100
CHANNELS = {'basic': 8, 'mutation': 13}


def encode_pair(ref, alt, mode):
    """Integer inputs (B,201); float32 channels-first output."""
    r = F.one_hot(ref.long(), 4).to(torch.float32)
    a = F.one_hot(alt.long(), 4).to(torch.float32)
    parts = [r, a]
    if mode == 'mutation':
        parts += [a-r, (ref != alt).unsqueeze(-1).to(torch.float32)]
    elif mode != 'basic':
        raise ValueError(mode)
    return torch.cat(parts, dim=-1).transpose(1, 2).contiguous()


class PairedCNN(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.conv = nn.Sequential(
            nn.Conv1d(CHANNELS[mode], 24, 7, padding=3), nn.ReLU(),
            nn.Conv1d(24, 32, 5, dilation=2, padding=4), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def embedding(self, x):
        h = self.conv(x)
        return torch.cat([h[:, :, CENTER], h.mean(dim=2), h.amax(dim=2)], dim=1)

    def forward(self, x):
        return self.head(self.embedding(x)).squeeze(1)
