"""
corn_models.py — CORN ordinal head on the V12 Autoregressive GRU (joshua_attempt)
=================================================================================

LEVER 1. Replaces ONLY the per-step output head of the evidential AR-GRU with a
CORN (Conditional Ordinal Regression for Neural networks) head
(Shi/Cao/Raschka, arXiv:2111.08851). The GRU encoder, region/cluster
embeddings, static MLP, and the autoregressive decoder are copied verbatim
from v12_models.ARGRUNet — nothing else changes, so CORN ablates cleanly.

For 6 classes (0..5) CORN has 5 conditional binary tasks per horizon:
    logit_0 -> P(y>0)
    logit_1 -> P(y>1 | y>0)
    ...
    logit_4 -> P(y>4 | y>3)
Cumulative (unconditional) probabilities are the running product of the
conditional sigmoids:  P(y>k) = Π_{j<=k} σ(logit_j)  (monotone non-increasing,
so the head is rank-consistent by construction).

Two things this file gets right for our pipeline:
  * AR feedback. The decoder feeds back E[score]/5. Under CORN,
    E[y] = Σ_{k=0..4} P(y>k)  (a clean identity, no class-prob detour).
  * Decode + calibration integration. `corn_logits_to_proba6` converts the
    5 cumulatives into a proper 6-class distribution
        P(y=0)=1-P(y>0);  P(y=k)=P(y>k-1)-P(y>k);  P(y=5)=P(y>4)
    so the existing rank-consistent median (cumsum>=0.5), decode_sweep.py's
    severity-quantile decode, and the frac_zero threshold (which reads
    proba[:,0]=P(y=0)=1-σ(logit_0)) all work UNCHANGED.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

PARENT = Path(__file__).resolve().parent.parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))


# ----------------------------------------------------------------------
# CORN loss (hand-rolled; ~15 lines, no coral-pytorch dependency)
# ----------------------------------------------------------------------
def corn_loss(logits, y, num_thresh=5):
    """Conditional ordinal loss for ONE horizon.

    logits:[B, num_thresh] raw conditional logits.  y:[B] int labels in 0..5.
    Task k is trained only on the conditional subset {y > k-1} (k>=1; task 0
    uses all samples), with target 1[y>k]. Mean BCE within each task, averaged
    over the tasks that had samples (Raschka's CORN formulation).
    """
    import torch
    import torch.nn.functional as F
    total = logits.new_zeros(())
    ntasks = 0
    for k in range(num_thresh):
        mask = torch.ones_like(y, dtype=torch.bool) if k == 0 else (y > (k - 1))
        if not bool(mask.any()):
            continue
        target = (y[mask] > k).float()
        total = total + F.binary_cross_entropy_with_logits(
            logits[mask, k], target, reduction="mean")
        ntasks += 1
    return total / max(1, ntasks)


# ----------------------------------------------------------------------
# CORN decode: conditional logits -> cumulative probs -> 6-class proba
# ----------------------------------------------------------------------
def corn_cumulative(logits):
    """logits:[...,5] -> cumulative P(y>0..4):[...,5] (monotone non-increasing)."""
    import torch
    cond = torch.sigmoid(logits)
    return torch.cumprod(cond, dim=-1)


def corn_expected_score(logits):
    """E[y] = sum_k P(y>k), shape [...] from logits[...,5]. For AR feedback."""
    return corn_cumulative(logits).sum(dim=-1)


def corn_logits_to_proba6(logits):
    """logits:[B,5] torch -> proba:[B,6] numpy (proper distribution, sums to 1)."""
    import torch
    cum = corn_cumulative(logits)                 # [B,5] = P(y>0..4)
    B = cum.shape[0]
    proba = torch.zeros(B, 6, device=cum.device, dtype=cum.dtype)
    proba[:, 0] = 1.0 - cum[:, 0]
    for k in range(1, 5):
        proba[:, k] = cum[:, k - 1] - cum[:, k]
    proba[:, 5] = cum[:, 4]
    proba = torch.clamp(proba, min=0.0)
    proba = proba / proba.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return proba.detach().cpu().numpy().astype(np.float32)


# ----------------------------------------------------------------------
# Network: ARGRUNet with a CORN head (encoder/decoder copied verbatim)
# ----------------------------------------------------------------------
def build_argru_corn(cfg):
    import torch
    import torch.nn as nn

    class CORNARGRUNet(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.cfg = c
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
            dec_in = c["dec_hidden"] + c["emb_horizon"] + 1   # +1 = E[score] feedback
            self.dec = nn.GRUCell(dec_in, c["dec_hidden"])
            # ---- the ONLY architectural change: one CORN head (5 thresholds) ----
            self.corn_head = nn.Linear(c["dec_hidden"], 5)

        def forward(self, seq, stat, ridx, cidx):
            B = seq.shape[0]
            _, h = self.enc(seq)
            enc = h[-1]
            er = self.emb_drop(self.emb_r(ridx))
            if not self.use_region_emb:
                er = er * 0.0
            ec = self.emb_drop(self.emb_c(cidx))
            ctx = self.ctx_mlp(torch.cat(
                [enc, er, ec, self.stat_mlp(stat)], dim=1))
            hdec = ctx
            prev = torch.zeros(B, 1, device=seq.device)
            corn_logits = []
            for t in range(5):
                he = self.emb_h(torch.full((B,), t, dtype=torch.long,
                                           device=seq.device))
                hdec = self.dec(torch.cat([ctx, he, prev], dim=1), hdec)
                cl = self.corn_head(hdec)                       # [B,5] cond. logits
                corn_logits.append(cl)
                # AR feedback: E[y] = sum_k P(y>k), normalized to ~[0,1]
                escore = corn_expected_score(cl).unsqueeze(1)   # [B,1] in [0,5]
                prev = (escore / 5.0).detach() if self.cfg["detach_feedback"] else escore / 5.0
            return torch.stack(corn_logits, 1)                  # [B,5,5]

    return CORNARGRUNet(cfg)


# ----------------------------------------------------------------------
# Predict: combined proba [n, 5, 6] (same contract as vm.predict_neural)
# ----------------------------------------------------------------------
def predict_neural_corn(model, loader, device):
    import torch
    model.eval()
    chunks = [[] for _ in range(5)]
    with torch.no_grad():
        for batch in loader:
            seq = batch["seq"].to(device); stat = batch["stat"].to(device)
            ridx = batch["ridx"].to(device); cidx = batch["cidx"].to(device)
            cl = model(seq, stat, ridx, cidx)                   # [B,5,5]
            for t in range(5):
                chunks[t].append(corn_logits_to_proba6(cl[:, t]))
    n = sum(a.shape[0] for a in chunks[0]) if chunks[0] else 0
    out = np.zeros((n, 5, 6), dtype=np.float32)
    for t in range(5):
        out[:, t, :] = np.concatenate(chunks[t], axis=0)
    return out
