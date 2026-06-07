"""
dann_train.py — combined label + domain-adversarial training loop
=================================================================

Mirrors v12_models.train_neural EXACTLY for the labeled drought objective
(same two-stage evidential/focal loss, same optimizer, scheduler, gradient
clip, early-stop-on-val-MAE), then ADDS the domain-adversarial term:

    total = label_loss(train, labels)            # unchanged baseline objective
          + dann_alpha * domain_loss(train ∪ test)   # via Gradient Reversal

Source-domain (train) windows are reused from the SAME forward pass that
produced the label loss (label 0). Target-domain (test) windows come from an
unlabeled loop over the test sequence bank (label 1). The GRL lambda follows
the Ganin schedule (dann_models.dann_lambda).

With use_dann=False this collapses to the baseline train_neural loop, giving a
clean ablation (identical architecture, domain loss simply switched off).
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

from models.dann_models import dann_lambda


def _cycle(loader):
    """Infinite iterator over an unlabeled loader (target domain)."""
    while True:
        for b in loader:
            yield b


def train_dann(model, train_loader, val_loader, domain_loader, cfg, device,
               sev_class_counts=None, val_y=None, use_dann=True):
    import torch
    import torch.nn.functional as F
    from v12_models import (edl_loss, focal_bce_with_logits,
                            class_balanced_weights, predict_neural,
                            proba_to_median)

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
    dann_alpha = cfg.get("dann_alpha", 1.0)
    dann_gamma = cfg.get("dann_gamma", 10.0)
    total_steps = cfg["epochs"] * max(1, len(train_loader))
    step = 0
    dom_iter = _cycle(domain_loader) if use_dann else None

    best_mae, best_state, bad = 1e9, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        run = 0.0
        run_dom = 0.0
        dom_correct = dom_total = 0
        for batch in train_loader:
            seq = batch["seq"].to(device); stat = batch["stat"].to(device)
            ridx = batch["ridx"].to(device); cidx = batch["cidx"].to(device)
            y = batch["y"].to(device)

            lam = dann_lambda(step, total_steps, dann_gamma) if use_dann else 0.0
            bl, sl, dl_s = model(seq, stat, ridx, cidx,
                                 grl_lambda=lam, return_domain=True)

            # ---- labeled drought objective (identical to train_neural) ----
            label_loss = 0.0
            for t in range(5):
                yt = y[:, t]
                yb = (yt >= 1).long()
                if head == "evidential":
                    lb, _ = edl_loss(bl[:, t], yb, 2, kl_coef=kl_coef)
                else:
                    lb = focal_bce_with_logits(
                        bl[:, t, 1] - bl[:, t, 0], yb.float(),
                        gamma=cfg.get("focal_gamma", 1.0), pos_weight=pos_weight)
                label_loss = label_loss + lb
                m = yt >= 1
                if m.any():
                    ys = (yt[m] - 1).long()
                    if head == "evidential":
                        ls, _ = edl_loss(sl[:, t][m], ys, 5, kl_coef=kl_coef)
                    else:
                        ls = F.cross_entropy(sl[:, t][m], ys, weight=sev_w)
                    label_loss = label_loss + ls
            label_loss = label_loss / 5.0

            # ---- domain-adversarial objective (train=0, test=1) ----
            if use_dann:
                tb = next(dom_iter)
                seq_t = tb["seq"].to(device); stat_t = tb["stat"].to(device)
                ridx_t = tb["ridx"].to(device); cidx_t = tb["cidx"].to(device)
                _, _, dl_t = model(seq_t, stat_t, ridx_t, cidx_t,
                                   grl_lambda=lam, return_domain=True)
                dom_logits = torch.cat([dl_s, dl_t], dim=0)
                dom_labels = torch.cat([
                    torch.zeros(dl_s.shape[0], device=device),
                    torch.ones(dl_t.shape[0], device=device)], dim=0)
                dom_loss = F.binary_cross_entropy_with_logits(dom_logits, dom_labels)
                loss = label_loss + dann_alpha * dom_loss
                run_dom += float(dom_loss.detach().cpu())
                with torch.no_grad():
                    pred_d = (torch.sigmoid(dom_logits) >= 0.5).float()
                    dom_correct += int((pred_d == dom_labels).sum().cpu())
                    dom_total += int(dom_labels.shape[0])
            else:
                loss = label_loss

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 5.0))
            opt.step()
            run += float(label_loss.detach().cpu()) * seq.shape[0]
            step += 1
        sched.step()

        proba = predict_neural(model, val_loader, device, head)
        if val_y is not None:
            maes = [np.abs(proba_to_median(proba[:, t]) - val_y[:, t]).mean()
                    for t in range(5)]
            vmae = float(np.mean(maes))
        else:
            vmae = run / max(1, len(train_loader.dataset))

        msg = (f"  [ep {ep+1:>2d}/{cfg['epochs']}] "
               f"label_loss={run/max(1,len(train_loader.dataset)):.4f}  "
               f"val_MAE={vmae:.4f}")
        if use_dann:
            dacc = dom_correct / max(1, dom_total)
            msg += (f"  lam={lam:.3f}  dom_loss={run_dom/max(1,len(train_loader)):.4f}"
                    f"  dom_acc={dacc:.3f}")
        msg += f"  ({time.time()-t0:.0f}s)"
        print(msg)
        # NOTE: dom_acc near 0.5 == encoder features are domain-invariant (good).
        # dom_acc pinned near 1.0 while val_MAE creeps up => lambda too HIGH /
        # adversary too strong; dom_acc stuck near 1.0 with no movement => too LOW.

        if vmae < best_mae - 1e-4:
            best_mae, bad = vmae, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 4):
                print(f"  early stop @ ep {ep+1} (best val_MAE={best_mae:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_mae
