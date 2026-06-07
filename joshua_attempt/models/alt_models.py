"""
alt_models.py — alternative sequence encoders for the AR head (joshua_attempt)
=============================================================================

New ensemble diversity from swapping ONLY the sequence encoder of the AR net
(everything downstream — region/cluster embeddings, static MLP, autoregressive
decoder, evidential/CORN heads, decode — is identical to v12_models /
corn_models). Architecture diversity is what's been driving the blend gains, so
an LSTM / TCN / Transformer member is decorrelated from the GRU members.

    build_alt(cfg)  with cfg["encoder"] in {gru, lstm, tcn, transformer}
                    and cfg["head"]    in {evidential, softmax, corn}

forward contract matches the existing models so the stock train/predict reuse:
  * head == corn         -> returns corn_logits [B,5,5]   (use corn_train / predict_neural_corn)
  * head in evid/softmax -> returns (bin[B,5,2], sev[B,5,5]) (use vm.train_neural / vm.predict_neural)
"""
from __future__ import annotations
import sys
from pathlib import Path

PARENT = Path(__file__).resolve().parent.parent.parent
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


def _make_encoder(cfg):
    import torch
    import torch.nn as nn

    C, H = cfg["n_channels"], cfg["enc_hidden"]
    L = cfg["enc_layers"]
    drop = cfg["dropout"]
    etype = cfg.get("encoder", "gru")

    class GRUEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(C, H, num_layers=L, batch_first=True,
                              dropout=drop if L > 1 else 0.0)

        def forward(self, seq):
            _, h = self.rnn(seq)
            return h[-1]

    class LSTMEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(C, H, num_layers=L, batch_first=True,
                               dropout=drop if L > 1 else 0.0)

        def forward(self, seq):
            _, (h, _) = self.rnn(seq)
            return h[-1]

    class TCNEnc(nn.Module):
        """Dilated causal conv stack; take the last timestep as the context."""
        def __init__(self):
            super().__init__()
            chans = [C, H, H, H]
            dils = [1, 2, 4]
            layers = []
            for i, d in enumerate(dils):
                layers += [nn.Conv1d(chans[i], chans[i + 1], kernel_size=3,
                                     padding=2 * d, dilation=d),
                           nn.ReLU(), nn.Dropout(drop)]
            self.net = nn.Sequential(*layers)

        def forward(self, seq):
            x = seq.transpose(1, 2)              # [B,C,L]
            y = self.net(x)                      # [B,H,L(+pad)]
            return y[:, :, seq.shape[1] - 1]     # causal: last valid step -> [B,H]

    class TransformerEnc(nn.Module):
        def __init__(self, max_len=160):
            super().__init__()
            self.proj = nn.Linear(C, H)
            self.pos = nn.Parameter(torch.zeros(1, max_len, H))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=H, nhead=4, dim_feedforward=2 * H,
                dropout=drop, batch_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, num_layers=max(2, L))

        def forward(self, seq):
            x = self.proj(seq) + self.pos[:, :seq.shape[1]]
            return self.enc(x).mean(dim=1)       # mean-pool over time -> [B,H]

    return {"gru": GRUEnc, "lstm": LSTMEnc, "tcn": TCNEnc,
            "transformer": TransformerEnc}[etype]()


def build_alt(cfg):
    import torch
    import torch.nn as nn
    from v12_models import alpha_from_logits
    from models.corn_models import corn_expected_score

    is_corn = cfg["head"] == "corn"

    class ARNet(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.cfg = c
            self.encoder = _make_encoder(c)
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
                nn.Linear(ctx_in, c["dec_hidden"]), nn.ReLU(), nn.Dropout(c["dropout"]))
            self.dec = nn.GRUCell(c["dec_hidden"] + c["emb_horizon"] + 1, c["dec_hidden"])
            if is_corn:
                self.corn_head = nn.Linear(c["dec_hidden"], 5)
            else:
                self.bin_head = nn.Linear(c["dec_hidden"], 2)
                self.sev_head = nn.Linear(c["dec_hidden"], 5)

        def forward(self, seq, stat, ridx, cidx):
            B = seq.shape[0]
            enc = self.encoder(seq)
            er = self.emb_drop(self.emb_r(ridx))
            if not self.use_region_emb:
                er = er * 0.0
            ec = self.emb_drop(self.emb_c(cidx))
            ctx = self.ctx_mlp(torch.cat([enc, er, ec, self.stat_mlp(stat)], dim=1))
            hdec = ctx
            prev = torch.zeros(B, 1, device=seq.device)
            corn_l, bin_l, sev_l = [], [], []
            for t in range(5):
                he = self.emb_h(torch.full((B,), t, dtype=torch.long, device=seq.device))
                hdec = self.dec(torch.cat([ctx, he, prev], dim=1), hdec)
                if is_corn:
                    cl = self.corn_head(hdec)
                    corn_l.append(cl)
                    escore = corn_expected_score(cl).unsqueeze(1)
                else:
                    bl = self.bin_head(hdec); sl = self.sev_head(hdec)
                    bin_l.append(bl); sev_l.append(sl)
                    if self.cfg["head"] == "evidential":
                        pa = alpha_from_logits(bl); pa = pa / pa.sum(1, keepdim=True)
                        pd = pa[:, 1:2]
                        sa = alpha_from_logits(sl); sa = sa / sa.sum(1, keepdim=True)
                    else:
                        pd = torch.softmax(bl, dim=1)[:, 1:2]
                        sa = torch.softmax(sl, dim=1)
                    ks = torch.arange(1, 6, device=seq.device).float().view(1, 5)
                    escore = pd * (sa * ks).sum(1, keepdim=True)
                prev = (escore / 5.0).detach() if self.cfg["detach_feedback"] else escore / 5.0
            if is_corn:
                return torch.stack(corn_l, 1)                  # [B,5,5]
            return torch.stack(bin_l, 1), torch.stack(sev_l, 1)  # [B,5,2],[B,5,5]

    return ARNet(cfg)