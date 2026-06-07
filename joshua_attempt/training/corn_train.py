"""
corn_train.py — training loop for the CORN AR-GRU (joshua_attempt)
=================================================================

Mirrors v12_models.train_neural (AdamW + cosine schedule + grad clip +
early-stop on gap-aware val macro-MAE) but swaps the two-stage evidential/
focal loss for the CORN conditional-ordinal loss summed over the 5 horizons.
Decode for the val metric uses the same rank-consistent median as the rest of
the pipeline (proba_to_median over the CORN-derived 6-class distribution).
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np

PARENT = Path(__file__).resolve().parent.parent.parent
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from models.corn_models import corn_loss, predict_neural_corn


def train_corn(model, train_loader, val_loader, cfg, device, val_y=None):
    import torch
    from v12_models import proba_to_median

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    best_mae, best_state, bad = 1e9, None, 0

    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        run = 0.0
        for batch in train_loader:
            seq = batch["seq"].to(device); stat = batch["stat"].to(device)
            ridx = batch["ridx"].to(device); cidx = batch["cidx"].to(device)
            y = batch["y"].to(device)                           # [B,5]
            cl = model(seq, stat, ridx, cidx)                   # [B,5,5]
            loss = cl.new_zeros(())
            for t in range(5):
                loss = loss + corn_loss(cl[:, t], y[:, t], num_thresh=5)
            loss = loss / 5.0
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 5.0))
            opt.step()
            run += float(loss.detach().cpu()) * seq.shape[0]
        sched.step()

        proba = predict_neural_corn(model, val_loader, device)  # [n,5,6]
        if val_y is not None:
            vmae = float(np.mean([np.abs(proba_to_median(proba[:, t]) - val_y[:, t]).mean()
                                  for t in range(5)]))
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
