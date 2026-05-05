"""LeWM-RIDe: Rollout + Inverse-Dynamics extension of LeWM/JEPA.

Two complementary additions to the LeWM training objective:

1. Multi-step student-forced Rollout loss (MSR). The vanilla LeWM trains a
   1-step latent predictor but at planning time it must roll out K>=5 steps
   autoregressively. We close this train/test mismatch by rolling out the
   predictor K steps during training (using its own predictions as input)
   and matching against encoded targets at every step.

2. Inverse Dynamics auxiliary loss (IDM). A small MLP g(z_t, z_{t+1}) -> a_t
   trained jointly with the rest of the model. This forces the encoder to
   retain action-relevant features (not just slow features), addressing the
   limitation that paper section "Limitations & Future Work" calls out.

Both modifications keep the encoder + predictor + projector + sigreg recipe
unchanged so we can compare apples-to-apples.
"""

import torch
import torch.nn as nn
from einops import rearrange

from jepa import JEPA


class InverseDynamicsHead(nn.Module):
    """Predict a_t from (z_t, z_{t+1}). Small MLP, well below encoder size."""

    def __init__(self, emb_dim, action_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * emb_dim),
            nn.Linear(2 * emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, z_t, z_t1):
        x = torch.cat([z_t, z_t1], dim=-1)
        return self.net(x)


def multistep_rollout(model: JEPA, ctx_emb: torch.Tensor,
                      act_emb_full: torch.Tensor, K: int,
                      history_size: int) -> torch.Tensor:
    """Student-forced K-step rollout.

    Args:
        ctx_emb: (B, H, D) latent context (encoded ground-truth frames 0..H-1)
        act_emb_full: (B, H+K-1, D_act) action embeddings starting at t=0
            (we need actions for steps 0..H+K-2 to predict states 1..H+K-1)
        K: number of rollout steps
        history_size: H, predictor input length

    Returns:
        preds: (B, K, D) predicted latents at positions H, H+1, ..., H+K-1
    """
    H = history_size
    running = ctx_emb.clone()  # (B, H, D)
    out = []
    for k in range(K):
        # window of H states ending at position H+k-1, with corresponding actions
        # actions used: positions k..k+H-1
        a_window = act_emb_full[:, k:k + H]
        pred_full = model.predict(running, a_window)  # (B, H, D), causal
        next_pred = pred_full[:, -1:]                 # (B, 1, D) = ẑ_{H+k}
        out.append(next_pred)
        # shift: drop oldest, append new prediction
        running = torch.cat([running[:, 1:], next_pred], dim=1)
    return torch.cat(out, dim=1)  # (B, K, D)


class JEPAWithIDM(JEPA):
    """Wrapper that adds an inverse-dynamics head; preserves JEPA API."""

    def __init__(self, encoder, predictor, action_encoder, projector, pred_proj,
                 idm_head=None):
        super().__init__(encoder, predictor, action_encoder, projector, pred_proj)
        self.idm_head = idm_head if idm_head is not None else nn.Identity()

    def predict_action(self, z_t, z_t1):
        return self.idm_head(z_t, z_t1)
