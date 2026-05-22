"""
v12_models.py — Neural stack for V12
====================================

Pieces (all toggleable from main_v12):

  * Device picker: AMD GPU via torch-directml, else CUDA, else CPU.
  * ARGRUNet: GRU encoder over the daily weather window + region &
    cluster embeddings + static-feature MLP, then an **autoregressive**
    GRU decoder that emits the 5 weekly horizons one at a time, feeding
    its own predicted E[score] back in (the "autoregression GRU" ask).
    Per horizon it produces a **two-stage** output: a binary drought
    gate (2-class) and a severity head (5-class), combined exactly like
    V9/V10:  P(0)=1-p_d ; P(k>=1)=p_d * p_sev(k).
  * Heads can be plain **softmax** or **evidential** (Dirichlet / EDL,
    per the KDD'25 "Evidential Alignment" paper) which also yields an
    epistemic uncertainty u = K / sum(alpha).
  * Imbalance: focal binary loss + class-balanced severity weights.
  * Evidential calibration: uncertainty-guided head fine-tune to
    suppress spurious shortcuts (region/season) and lift worst-group MAE.
  * SAITS (PyPOTS) self-supervised denoiser over big windows ->
    reconstruction-residual features (the "impute time series" ask).

MAE-optimal decode is the median of the combined 6-class distribution.
"""
from __future__ import annotations
import time
import numpy as np


# ----------------------------------------------------------------------
# Device
# ----------------------------------------------------------------------
def get_device(prefer="directml"):
    import torch
    if prefer == "directml":
        try:
            import torch_directml as dml
            d = dml.device()
            # smoke a tiny op
            _ = (torch.ones(2, 2, device=d) + 1).sum().item()
            return d, "directml"
        except Exception as e:
            print(f"[device] directml unavailable ({e}); falling back")
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    return torch.device("cpu"), "cpu"


def device_supports_digamma(device):
    import torch
    try:
        x = torch.tensor([1.5, 2.5], device=device)
        _ = torch.digamma(x).sum().item()
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------
def class_balanced_weights(counts, beta=0.999):
    counts = np.asarray(counts, dtype=np.float64)
    counts = np.where(counts <= 0, 1.0, counts)
    eff = 1.0 - np.power(beta, counts)
    w = (1.0 - beta) / eff
    w = w / w.sum() * len(counts)
    return w.astype(np.float32)


def focal_bce_with_logits(logit_pos, target, gamma=1.0, pos_weight=None):
    """Binary focal loss. logit_pos:[B], target:[B] in {0,1}."""
    import torch
    import torch.nn.functional as F
    p = torch.sigmoid(logit_pos)
    ce = F.binary_cross_entropy_with_logits(
        logit_pos, target.float(),
        pos_weight=pos_weight, reduction="none")
    pt = torch.where(target > 0.5, p, 1.0 - p)
    loss = ((1.0 - pt) ** gamma) * ce
    return loss.mean()


def edl_loss(logits, target_idx, n_class, kl_coef=0.0, eps=1e-8):
    """Evidential (Dirichlet) loss, Brier/MSE form (digamma-free core).

    logits:[B,K] raw -> evidence=softplus -> alpha=evidence+1.
    Returns scalar loss + per-sample uncertainty u=K/S (detached).
    The optional KL-to-uniform regularizer uses lgamma/digamma; it is
    only added when kl_coef>0 (caller can keep it 0 on devices lacking
    digamma).
    """
    import torch
    import torch.nn.functional as F
    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    y = F.one_hot(target_idx, n_class).float()
    # Brier risk + variance term (Sensoy et al. 2018, eq.5)
    err = ((y - p) ** 2).sum(dim=1)
    var = (p * (1.0 - p) / (S + 1.0)).sum(dim=1)
    loss = err + var
    if kl_coef > 0.0:
        alpha_tilde = y + (1.0 - y) * alpha            # remove evidence of true class
        loss = loss + kl_coef * _kl_dirichlet_uniform(alpha_tilde, n_class)
    u = (n_class / S.squeeze(1)).detach()
    return loss.mean(), u


def _kl_dirichlet_uniform(alpha, K):
    import torch
    S = alpha.sum(dim=1, keepdim=True)
    t1 = torch.lgamma(S.squeeze(1)) - torch.lgamma(alpha).sum(dim=1) \
        - (torch.lgamma(torch.ones_like(S.squeeze(1)) * 1.0) * 0)  # lgamma(1)=0
    t1 = t1 - torch.lgamma(torch.tensor(float(K), device=alpha.device)) * 0 \
        + torch.lgamma(torch.tensor(float(K), device=alpha.device))
    dig = torch.digamma(alpha) - torch.digamma(S)
    t2 = ((alpha - 1.0) * dig).sum(dim=1)
    return t1 + t2


def alpha_from_logits(logits):
    import torch.nn.functional as F
    return F.softplus(logits) + 1.0


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
def build_argru(cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ARGRUNet(nn.Module):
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
            # embedding dropout: stop the net memorizing per-region drought
            # level (spurious vs the held-out time window) -> better LB generalization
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
            self.bin_head = nn.Linear(c["dec_hidden"], 2)
            self.sev_head = nn.Linear(c["dec_hidden"], 5)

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
            bin_logits, sev_logits = [], []
            for t in range(5):
                he = self.emb_h(torch.full((B,), t, dtype=torch.long,
                                           device=seq.device))
                hdec = self.dec(torch.cat([ctx, he, prev], dim=1), hdec)
                bl = self.bin_head(hdec)                       # [B,2]
                sl = self.sev_head(hdec)                       # [B,5]
                bin_logits.append(bl)
                sev_logits.append(sl)
                # soft E[score] feedback (autoregressive)
                if self.cfg["head"] == "evidential":
                    pa = alpha_from_logits(bl); pa = pa / pa.sum(1, keepdim=True)
                    pd = pa[:, 1:2]
                    sa = alpha_from_logits(sl); sa = sa / sa.sum(1, keepdim=True)
                else:
                    pd = torch.softmax(bl, dim=1)[:, 1:2]
                    sa = torch.softmax(sl, dim=1)
                ks = torch.arange(1, 6, device=seq.device).float().view(1, 5)
                escore = (pd * (sa * ks).sum(1, keepdim=True))   # E[score]
                prev = (escore / 5.0).detach() if self.cfg["detach_feedback"] else escore / 5.0
            return torch.stack(bin_logits, 1), torch.stack(sev_logits, 1)  # [B,5,2],[B,5,5]

    return ARGRUNet(cfg)


# ----------------------------------------------------------------------
# Decode helpers
# ----------------------------------------------------------------------
def combine_proba(p_drought, p_sev):
    """p_drought:[n], p_sev:[n,5] -> full [n,6]."""
    n = p_drought.shape[0]
    out = np.zeros((n, 6), dtype=np.float32)
    out[:, 0] = 1.0 - p_drought
    out[:, 1:] = p_sev * p_drought[:, None]
    out = np.clip(out, 0.0, 1.0)
    rs = out.sum(1, keepdims=True)
    return out / np.where(rs > 0, rs, 1.0)


def proba_to_median(proba):
    return (np.cumsum(proba, axis=1) >= 0.5).argmax(axis=1).astype(np.float32)


def proba_to_mean(proba):
    return proba @ np.arange(proba.shape[1], dtype=np.float32)


def _logits_to_proba(bl, sl, head):
    """bl:[B,2], sl:[B,5] tensors -> (p_drought[B], p_sev[B,5]) numpy."""
    import torch
    if head == "evidential":
        ab = alpha_from_logits(bl); pb = (ab / ab.sum(1, keepdim=True))
        as_ = alpha_from_logits(sl); ps = (as_ / as_.sum(1, keepdim=True))
    else:
        pb = torch.softmax(bl, dim=1)
        ps = torch.softmax(sl, dim=1)
    return pb[:, 1].detach().cpu().numpy(), ps.detach().cpu().numpy()


# ----------------------------------------------------------------------
# Train / predict
# ----------------------------------------------------------------------
def train_neural(model, train_loader, val_loader, cfg, device,
                 sev_class_counts=None, val_y=None):
    import torch
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    pos_weight = None
    if cfg.get("bin_pos_weight"):
        pos_weight = torch.tensor(float(cfg["bin_pos_weight"]), device=device)
    sev_w = None
    if cfg.get("sev_class_balanced") and sev_class_counts is not None:
        sev_w = torch.tensor(class_balanced_weights(sev_class_counts,
                             cfg.get("cb_beta", 0.999)), device=device)
    head = cfg["head"]
    kl_coef = cfg.get("kl_coef", 0.0)
    best_mae, best_state, bad = 1e9, None, 0
    import torch.nn.functional as F

    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        run = 0.0
        for batch in train_loader:
            seq = batch["seq"].to(device); stat = batch["stat"].to(device)
            ridx = batch["ridx"].to(device); cidx = batch["cidx"].to(device)
            y = batch["y"].to(device)                          # [B,5]
            bl, sl = model(seq, stat, ridx, cidx)              # [B,5,2],[B,5,5]
            loss = 0.0
            for t in range(5):
                yt = y[:, t]
                yb = (yt >= 1).long()
                if head == "evidential":
                    lb, _ = edl_loss(bl[:, t], yb, 2, kl_coef=kl_coef)
                else:
                    lb = focal_bce_with_logits(
                        bl[:, t, 1] - bl[:, t, 0], yb.float(),
                        gamma=cfg.get("focal_gamma", 1.0), pos_weight=pos_weight)
                loss = loss + lb
                m = yt >= 1
                if m.any():
                    ys = (yt[m] - 1).long()
                    if head == "evidential":
                        ls, _ = edl_loss(sl[:, t][m], ys, 5, kl_coef=kl_coef)
                    else:
                        ls = F.cross_entropy(sl[:, t][m], ys, weight=sev_w)
                    loss = loss + ls
            loss = loss / 5.0
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 5.0))
            opt.step()
            run += float(loss.detach().cpu()) * seq.shape[0]
        sched.step()
        # validation MAE (macro over horizons)
        proba = predict_neural(model, val_loader, device, head)  # [n,5,6]
        if val_y is not None:
            maes = [np.abs(proba_to_median(proba[:, t]) - val_y[:, t]).mean()
                    for t in range(5)]
            vmae = float(np.mean(maes))
        else:
            vmae = run / max(1, len(train_loader.dataset))
        print(f"  [ep {ep+1:>2d}/{cfg['epochs']}] train_loss="
              f"{run/max(1,len(train_loader.dataset)):.4f}  val_MAE={vmae:.4f}  "
              f"({time.time()-t0:.0f}s)")
        if vmae < best_mae - 1e-4:
            best_mae, bad = vmae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 4):
                print(f"  early stop @ ep {ep+1} (best val_MAE={best_mae:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_mae


def predict_neural(model, loader, device, head):
    """Returns combined proba [n, 5, 6]."""
    import torch
    model.eval()
    pds = [[] for _ in range(5)]
    pss = [[] for _ in range(5)]
    with torch.no_grad():
        for batch in loader:
            seq = batch["seq"].to(device); stat = batch["stat"].to(device)
            ridx = batch["ridx"].to(device); cidx = batch["cidx"].to(device)
            bl, sl = model(seq, stat, ridx, cidx)
            for t in range(5):
                pd, ps = _logits_to_proba(bl[:, t], sl[:, t], head)
                pds[t].append(pd); pss[t].append(ps)
    n = sum(len(a) for a in pds[0]) if pds[0] else 0
    out = np.zeros((n, 5, 6), dtype=np.float32)
    for t in range(5):
        pdv = np.concatenate(pds[t]); psv = np.concatenate(pss[t])
        out[:, t, :] = combine_proba(pdv, psv)
    return out


# ----------------------------------------------------------------------
# Evidential calibration (paper stage 2): uncertainty-guided head fine-tune
# ----------------------------------------------------------------------
def evidential_calibration(model, calib_loader, device, cfg):
    """Freeze encoder; fine-tune heads, up-weighting high-uncertainty
    (minority-group / spurious-failure) samples with class balancing."""
    import torch
    import torch.nn.functional as F
    print("[evid-calib] uncertainty-guided head fine-tune ...")
    for name, p in model.named_parameters():
        p.requires_grad = ("head" in name or "dec" in name)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.get("calib_lr", 5e-4))
    model.train()
    for ep in range(cfg.get("calib_epochs", 2)):
        t0 = time.time(); run = 0.0
        for batch in calib_loader:
            seq = batch["seq"].to(device); stat = batch["stat"].to(device)
            ridx = batch["ridx"].to(device); cidx = batch["cidx"].to(device)
            y = batch["y"].to(device)
            bl, sl = model(seq, stat, ridx, cidx)
            loss = 0.0
            for t in range(5):
                yt = y[:, t]; yb = (yt >= 1).long()
                lb, ub = edl_loss(bl[:, t], yb, 2)
                w = (1.0 + ub)                              # upweight uncertain
                loss = loss + (lb * w.mean())
                m = yt >= 1
                if m.any():
                    ys = (yt[m] - 1).long()
                    ls, us = edl_loss(sl[:, t][m], ys, 5)
                    loss = loss + ls * (1.0 + us.mean())
            loss = loss / 5.0
            opt.zero_grad(); loss.backward(); opt.step()
            run += float(loss.detach().cpu())
        print(f"  [calib ep {ep+1}] loss={run/max(1,len(calib_loader)):.4f} "
              f"({time.time()-t0:.0f}s)")
    for p in model.parameters():
        p.requires_grad = True
    return model


# ----------------------------------------------------------------------
# SAITS (PyPOTS) — self-supervised denoiser over big windows
# ----------------------------------------------------------------------
def train_saits(window_sample, cfg, device_str):
    """window_sample: [n, L, C] float32 (standardized, no NaN).
    Trains SAITS with self-supervised masking; returns the fitted model."""
    from pypots.imputation import SAITS
    n, L, C = window_sample.shape
    print(f"[saits] training on {n:,} windows L={L} C={C} ...")
    saits = SAITS(
        n_steps=L, n_features=C,
        n_layers=cfg.get("saits_layers", 2),
        d_model=cfg.get("saits_dmodel", 128),
        n_heads=cfg.get("saits_heads", 4),
        d_k=cfg.get("saits_dk", 32), d_v=cfg.get("saits_dv", 32),
        d_ffn=cfg.get("saits_dffn", 128),
        dropout=cfg.get("saits_dropout", 0.1),
        epochs=cfg.get("saits_epochs", 5),
        batch_size=cfg.get("saits_batch", 256),
        device=device_str,
    )
    saits.fit({"X": window_sample.astype(np.float32)})
    return saits


def saits_recon_error(saits, windows):
    """Mean abs reconstruction residual per window -> [n, C] feature block."""
    out = saits.impute({"X": windows.astype(np.float32)})
    if isinstance(out, dict):
        out = out.get("imputation", list(out.values())[0])
    resid = np.abs(np.asarray(out) - windows)
    return resid.mean(axis=1).astype(np.float32)   # [n, C]
