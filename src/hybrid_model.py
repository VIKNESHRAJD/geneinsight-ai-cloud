"""Stage 10 matched CNN ablations and fusion model."""
import torch
from torch import nn
from cnn_model import PairedCNN

MODES = ('frozen_cnn', 'frozen_hybrid', 'joint_cnn', 'joint_hybrid')

class HybridCNN(nn.Module):
    def __init__(self, mode, pretrained_state, mean, scale):
        super().__init__()
        if mode not in MODES: raise ValueError(mode)
        self.mode = mode
        self.frozen = mode.startswith('frozen_')
        self.use_hmm = mode.endswith('_hybrid')
        base = PairedCNN('mutation')
        base.load_state_dict(pretrained_state, strict=True)
        self.conv = base.conv
        self.conv.requires_grad_(not self.frozen)
        self.norm = nn.LayerNorm(96, elementwise_affine=False)
        self.register_buffer('hmm_mean', torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('hmm_scale', torch.as_tensor(scale, dtype=torch.float32).clone())
        # Same dimensions/initialization for controls: HMM input set to zero.
        self.head = nn.Sequential(nn.Linear(100,64), nn.ReLU(), nn.Dropout(.2),
                                  nn.Linear(64,32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32,1))

    def embedding(self, x):
        h = self.conv(x)
        return torch.cat((h[:,:,100], h.mean(dim=2), h.amax(dim=2)), dim=1)

    def forward_embedding(self, embedding, hmm):
        h = self.norm(embedding)
        z = (hmm - self.hmm_mean) / self.hmm_scale if self.use_hmm else torch.zeros_like(hmm)
        return self.head(torch.cat((h,z), dim=1)).squeeze(1)

    def forward(self, x, hmm):
        if self.frozen:
            with torch.no_grad(): h = self.embedding(x)
        else: h = self.embedding(x)
        return self.forward_embedding(h, hmm)
