"""
dann_models.py — DANN-augmented Autoregressive GRU (joshua_attempt)
==================================================================

This is an ADD-ON to the proven V12 evidential AR-GRU. It does NOT modify
any existing file. It re-defines the network with one extra branch:

    GRU encoder  ──► enc (context vector)  ──► [region/cluster/static fuse]
                          │                         │
                          │ Gradient Reversal       └──► AR decoder ──► bin/sev heads
                          ▼                                              (UNCHANGED)
                   domain classifier  ──► is this window TRAIN or TEST?

The Gradient Reversal Layer (GRL, Ganin & Lempitsky 2015) sits between the
encoder and the domain classifier. During backprop the encoder receives the
*negated* domain-loss gradient, so it is pushed to make the weather-sequence
features domain-INVARIANT (train ≈ test), while the domain classifier itself
still tries to tell them apart. Everything downstream of the encoder — the
evidential heads, the autoregressive decoder, the median decode — is byte-for-
byte identical to the baseline, so DANN can be ablated cleanly with a flag.

Reused unchanged from the parent package (imported, never copied logic that
matters): edl_loss, focal_bce_with_logits, class_balanced_weights,
alpha_from_logits, combine_proba, proba_to_median, predict_neural,
evidential_calibration.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

# Make the parent project importable (v12_models, v12_data, main_v10, ...)
PARENT = Path(__file__).resolve().parent.parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))


def dann_lambda(step: int, total_steps: int, gamma: float = 10.0) -> float:
    """Ganin et al. DANN schedule: ramp lambda 0 -> 1 over training.

        lambda_p = 2 / (1 + exp(-gamma * p)) - 1,   p = step / total_steps

    Starts near 0 (let the label task settle first) and saturates toward 1.
    """
    p = step / max(1, total_steps)
    return float(2.0 / (1.0 + np.exp(-gamma * p)) - 1.0)


def build_dann_argru(cfg):
    """Build the DANN-augmented ARGRUNet.

    Identical to v12_models.build_argru's ARGRUNet, plus:
      * a domain-classifier head (small MLP -> 1 logit)
      * a Gradient Reversal Layer in front of it
    forward(...) returns (bin_logits, sev_logits) by default so it is a drop-in
    for v12_models.predict_neural / evidential_calibration; pass
    return_domain=True (training only) to also get the domain logit.
    """
    import torch
    import torch.nn as nn
    from v12_models import alpha_from_logits

    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lambd):
            ctx.lambd = float(lambd)
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            # reverse + scale the gradient flowing back into the encoder
            return grad_output.neg() * ctx.lambd, None

    def grad_reverse(x, lambd):
        return GradReverse.apply(x, lambd)

    class DANNARGRUNet(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.cfg = c
            # ---- encoder + fusion + AR decoder: COPIED VERBATIM from
            #      v12_models.ARGRUNet so the label path is identical ----
            self.enc = nn.GRU(c["n_channels"], c["enc_hidden"],
                              num_layers=c["enc_layers"], batch_first=True,
                              dropout=c["dropout"] if c["enc_layers"] > 1 else 0.0,
                              bidirectional=False)
            self.emb_r = nn.Embedding(c["n_regions"], c["emb_region"])
            self.emb_c = nn.Embedding(c["n_clusters"], c["emb_cluster"])
            self.emb_h = nn.Embedding(5, c["emb_horizon"])
            self.emb_drop = nn.Dropout(c.get("emb_dropout", 0.3))
            self.use_region_emb = c.get("use_region_emb", True)
            self.stat_mlp = nn.Sequential(
                nn.Linear(c["n_static"], c["stat_hidden"]), nn.ReLU(),
                nn.Dropout(c["dropout"]),
                nn.Linear(c["stat_hidden"], c["stat_hidden"]), nn.ReLU())
            ctx_in = (c["enc_hidden"] + c["emb_region"] + c["emb_cluster"]
                      + c["stat_hidden"])
            self.ctx_mlp = nn.Sequential(
                nn.Linear(ctx_in, c["dec_hidden"]), nn.ReLU(),
                nn.Dropout(c["dropout"]))
            dec_in = c["dec_hidden"] + c["emb_horizon"] + 1
            self.dec = nn.GRUCell(dec_in, c["dec_hidden"])
            self.bin_head = nn.Linear(c["dec_hidden"], 2)
            self.sev_head = nn.Linear(c["dec_hidden"], 5)

            # ---- NEW: domain classifier head (+ GRL applied in forward) ----
            self.dann_feature = c.get("dann_feature", "enc")   # "enc" or "ctx"
            dfeat = c["enc_hidden"] if self.dann_feature == "enc" else c["dec_hidden"]
            dh = c.get("dann_hidden", 100)
            self.dom_head = nn.Sequential(
                nn.Linear(dfeat, dh), nn.ReLU(),
                nn.Dropout(c["dropout"]),
                nn.Linear(dh, 1))

        def forward(self, seq, stat, ridx, cidx, grl_lambda=0.0,
                    return_domain=False):
            B = seq.shape[0]
            _, h = self.enc(seq)
            enc = h[-1]                                    # GRU "context vector"
            er = self.emb_drop(self.emb_r(ridx))
            if not self.use_region_emb:
                er = er * 0.0
            ec = self.emb_drop(self.emb_c(cidx))
            ctx = self.ctx_mlp(torch.cat(
                [enc, er, ec, self.stat_mlp(stat)], dim=1))
            hdec = ctx
            prev = torch.zeros(B, 1, device=seq.device)
            bin_logits, sev_logits = [], []
            for t in range(5):
                he = self.emb_h(torch.full((B,), t, dtype=torch.long,
                                           device=seq.device))
                hdec = self.dec(torch.cat([ctx, he, prev], dim=1), hdec)
                bl = self.bin_head(hdec)
                sl = self.sev_head(hdec)
                bin_logits.append(bl)
                sev_logits.append(sl)
                if self.cfg["head"] == "evidential":
                    pa = alpha_from_logits(bl); pa = pa / pa.sum(1, keepdim=True)
                    pd = pa[:, 1:2]
                    sa = alpha_from_logits(sl); sa = sa / sa.sum(1, keepdim=True)
                else:
                    pd = torch.softmax(bl, dim=1)[:, 1:2]
                    sa = torch.softmax(sl, dim=1)
                ks = torch.arange(1, 6, device=seq.device).float().view(1, 5)
                escore = (pd * (sa * ks).sum(1, keepdim=True))
                prev = (escore / 5.0).detach() if self.cfg["detach_feedback"] else escore / 5.0
            bls = torch.stack(bin_logits, 1)               # [B,5,2]
            sls = torch.stack(sev_logits, 1)               # [B,5,5]
            if not return_domain:
                return bls, sls
            feat = enc if self.dann_feature == "enc" else ctx
            dom_logit = self.dom_head(grad_reverse(feat, grl_lambda)).squeeze(1)  # [B]
            return bls, sls, dom_logit

    return DANNARGRUNet(cfg)
