# %% [markdown]
# # Step 2 — Train sequence-ablation models (Kaggle GPU, or your Mac CPU)
#
# **Question tested:** how well can stenosis be graded with fewer MRI sequences?
# Four input configurations are compared, each trained with 3 random seeds:
#
# | config | sequences given to the model |
# |---|---|
# | `sagT2` | Sagittal T2/STIR only |
# | `sagT2_sagT1` | Sagittal T2 + Sagittal T1 |
# | `sagT2_axT2` | Sagittal T2 + Axial T2 |
# | `all` | all three |
#
# **Model:** a small ResNet-18 encodes each patch; for each of the 5 conditions a learned
# attention layer pools over the available patches, then predicts Normal/Mild vs Moderate vs Severe.
#
# **Kaggle settings:** Accelerator = GPU (T4 or P100); Internet = On (to download ImageNet weights;
# if Internet is off the model trains from scratch, which works but is weaker).
# Add your preprocessing output as an input (see the guide).
# Expected run time on a Kaggle GPU: roughly 1–2 hours for all 12 runs.
#
# **Output:** `preds_<config>_seed<k>.csv` (one row per patient x level x condition with
# probabilities), `attention_<config>_seed<k>.csv`, `model_<config>_seed<k>.pt`, `train_log.csv`.

# %%
import os, glob, time, math, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

def find_dir(fname, default):
    """Locate the preprocessing output whether it is in /kaggle/input/<anything> or local."""
    env = os.environ.get("LUMBAR_PREP")
    if env:
        return env
    hits = glob.glob(f"/kaggle/input/**/{fname}", recursive=True)
    return os.path.dirname(hits[0]) if hits else default

PREP_DIR = find_dir("crops.npy", "/kaggle/working")
OUT_DIR = os.environ.get("LUMBAR_OUT", "/kaggle/working")
os.makedirs(OUT_DIR, exist_ok=True)

CONFIGS = {                      # mask over [SagT2, SagT1, AxT2]
    "sagT2":       [1, 0, 0],
    "sagT2_sagT1": [1, 1, 0],
    "sagT2_axT2":  [1, 0, 1],
    "all":         [1, 1, 1],
}
ONLY = os.environ.get("LUMBAR_CONFIGS")          # e.g. "all,sagT2" to run a subset
if ONLY:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in ONLY.split(",")}
SEEDS = [int(s) for s in os.environ.get("LUMBAR_SEEDS", "0,1,2").split(",")]
EPOCHS = int(os.environ.get("LUMBAR_EPOCHS", "15"))
BATCH = int(os.environ.get("LUMBAR_BATCH", "32"))
LR = 3e-4
PRETRAINED = os.environ.get("LUMBAR_PRETRAINED", "1") == "1"
NUM_WORKERS = int(os.environ.get("LUMBAR_LOADER_WORKERS", "2"))
CLASS_WEIGHTS = torch.tensor([1.0, 2.0, 4.0])    # same weighting as the RSNA challenge metric

CONDITIONS = ["spinal_canal_stenosis",
              "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing",
              "left_subarticular_stenosis", "right_subarticular_stenosis"]
SERIES_TYPES = ["Sagittal T2/STIR", "Sagittal T1", "Axial T2"]

if torch.cuda.is_available():
    DEVICE = "cuda"
elif os.environ.get("LUMBAR_USE_MPS") == "1" and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print("Device:", DEVICE, "| data from:", PREP_DIR)

# %%
crops = np.load(os.path.join(PREP_DIR, "crops.npy"), mmap_mode="r")   # [N, 3 series, 5 points, 3 slices, H, W]
avail = np.load(os.path.join(PREP_DIR, "avail.npy"))                  # [N, 3, 5]
labels = np.load(os.path.join(PREP_DIR, "labels.npy"))                # [N, 5]  (-1 = missing)
index = pd.read_csv(os.path.join(PREP_DIR, "index.csv"))
splits = pd.read_csv(os.path.join(PREP_DIR, "splits.csv"))
index = index.merge(splits, on="study_id", how="left")
rows = {s: np.where(index.split.values == s)[0] for s in ["train", "val", "cal", "test"]}
print({k: len(v) for k, v in rows.items()}, "level-rows")


class LevelDataset(torch.utils.data.Dataset):
    def __init__(self, idx, series_mask, train):
        self.idx, self.train = idx, train
        self.mask = np.array(series_mask, np.uint8)[:, None]           # [3,1]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.idx[i]
        x = torch.from_numpy(np.array(crops[r], dtype=np.float32) / 255.0)   # [3,5,3,H,W]
        m = torch.from_numpy((avail[r] * self.mask).astype(np.float32))     # [3,5]
        if self.train:
            # light augmentation: intensity jitter + small shifts (no flips: left/right matter)
            x = x * (0.8 + 0.4 * torch.rand(3, 5, 1, 1, 1)) + 0.05 * torch.randn(3, 5, 1, 1, 1)
            dx, dy = np.random.randint(-4, 5, size=2)
            x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(-2, -1))
            # randomly drop single patches so the model copes with missing views
            m = m * (torch.rand_like(m) > 0.1).float()
        x = (x - 0.45) / 0.25
        return x, m, torch.from_numpy(labels[r]), r


class LevelModel(nn.Module):
    def __init__(self, pretrained=True, n_cond=5, n_cls=3, d=256):
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
                torchvision.models.resnet18(weights=weights)    # triggers download / cache check
            except Exception as e:
                print("Could not load pretrained weights, training from scratch:", e)
                weights = None
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Identity()
        self.enc = net
        self.proj = nn.Linear(512, d)
        self.series_emb = nn.Parameter(torch.zeros(3, 1, d))
        self.point_emb = nn.Parameter(torch.zeros(1, 5, d))
        nn.init.normal_(self.series_emb, std=0.02); nn.init.normal_(self.point_emb, std=0.02)
        self.query = nn.Parameter(torch.randn(n_cond, d) * 0.02)
        self.head = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, n_cls))
                                   for _ in range(n_cond)])

    def forward(self, x, m):
        B, S, P, C, H, W = x.shape
        flat_m = m.view(B * S * P) > 0
        feats = torch.zeros(B * S * P, 512, device=x.device, dtype=x.dtype)
        if flat_m.any():                                  # only encode patches that exist
            feats[flat_m] = self.enc(x.view(B * S * P, C, H, W)[flat_m])
        t = self.proj(feats).view(B, S, P, -1) + self.series_emb + self.point_emb
        t = t.view(B, S * P, -1)                                          # tokens
        att = torch.einsum("bnd,cd->bcn", t, self.query) / math.sqrt(t.shape[-1])
        att = att.masked_fill((m.view(B, 1, S * P) == 0), -1e4).softmax(-1)  # [B, cond, tokens]
        pooled = torch.einsum("bcn,bnd->bcd", att, t)
        logits = torch.stack([h(pooled[:, k]) for k, h in enumerate(self.head)], 1)  # [B, cond, 3]
        return logits, att


def weighted_ce(logits, y):
    ok = y >= 0
    if ok.sum() == 0:
        return logits.sum() * 0
    return F.cross_entropy(logits[ok], y[ok], weight=CLASS_WEIGHTS.to(logits.device))


@torch.no_grad()
def predict(model, loader):
    model.eval()
    P, A, R = [], [], []
    for x, m, y, r in loader:
        logits, att = model(x.to(DEVICE), m.to(DEVICE))
        P.append(logits.float().softmax(-1).cpu()); A.append(att.float().cpu()); R.append(r)
    return torch.cat(P).numpy(), torch.cat(A).numpy(), torch.cat(R).numpy()


def comp_logloss(probs, rows_idx):
    """RSNA-style class-weighted log loss over all labelled conditions."""
    y = labels[rows_idx]
    ok = y >= 0
    p = np.clip(probs[ok, y[ok]] if False else np.take_along_axis(probs, np.maximum(y, 0)[..., None], -1)[..., 0][ok], 1e-7, 1)
    w = CLASS_WEIGHTS.numpy()[y[ok]]
    return float(-(w * np.log(p)).sum() / w.sum())


def to_frame(probs, rr, cfg, seed):
    out = []
    for k, cond in enumerate(CONDITIONS):
        df = index.iloc[rr][["study_id", "level", "split"]].copy()
        df["condition"] = cond
        df["label"] = labels[rr, k]
        df["p_normal_mild"], df["p_moderate"], df["p_severe"] = probs[:, k, 0], probs[:, k, 1], probs[:, k, 2]
        df["config"], df["seed"] = cfg, seed
        out.append(df)
    return pd.concat(out, ignore_index=True)


def run(cfg, mask, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mk = lambda part, train: torch.utils.data.DataLoader(
        LevelDataset(rows[part], mask, train), batch_size=BATCH, shuffle=train,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"), drop_last=train)
    dl_tr = mk("train", True)
    model = LevelModel(PRETRAINED).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    steps = EPOCHS * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(steps, 1), pct_start=0.1)
    use_amp = DEVICE == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best, best_state, log = 1e9, None, []
    for ep in range(EPOCHS):
        model.train(); t0 = time.time(); tot = 0
        for x, m, y, _ in dl_tr:
            x, m, y = x.to(DEVICE), m.to(DEVICE), y.to(DEVICE)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits, _ = model(x, m)
            loss = weighted_ce(logits.float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        pv, _, rv = predict(model, mk("val", False))
        vl = comp_logloss(pv, rv)
        log.append(dict(config=cfg, seed=seed, epoch=ep + 1, train_loss=tot / max(len(dl_tr), 1),
                        val_weighted_logloss=vl, minutes=(time.time() - t0) / 60))
        print(f"[{cfg} s{seed}] epoch {ep+1}/{EPOCHS} train {log[-1]['train_loss']:.3f} "
              f"val {vl:.3f} ({log[-1]['minutes']:.1f} min)", flush=True)
        if vl < best:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT_DIR, f"model_{cfg}_seed{seed}.pt"))
    frames, atts = [], []
    for part in ["val", "cal", "test"]:
        p, a, r = predict(model, mk(part, False))
        frames.append(to_frame(p, r, cfg, seed))
        if part == "test":
            # average attention given to each sequence, per condition (interpretability)
            S = len(SERIES_TYPES)
            a = a.reshape(a.shape[0], a.shape[1], S, -1).sum(-1).mean(0)   # [cond, series]
            atts = pd.DataFrame(a, index=CONDITIONS, columns=SERIES_TYPES)
    pd.concat(frames).to_csv(os.path.join(OUT_DIR, f"preds_{cfg}_seed{seed}.csv"), index=False)
    atts.to_csv(os.path.join(OUT_DIR, f"attention_{cfg}_seed{seed}.csv"))
    return log

# %%
all_logs = []
for cfg, mask in CONFIGS.items():
    for seed in SEEDS:
        if os.path.exists(os.path.join(OUT_DIR, f"preds_{cfg}_seed{seed}.csv")):
            print("skip (already done):", cfg, seed); continue
        all_logs += run(cfg, mask, seed)
        pd.DataFrame(all_logs).to_csv(os.path.join(OUT_DIR, "train_log.csv"), index=False)
print("All training finished.")
