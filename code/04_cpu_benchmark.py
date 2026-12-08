"""
Step 4 — CPU inference benchmark (run on your Mac)

Shows how fast each trained model grades one patient (5 disc levels) on an ordinary CPU,
which supports the "runs without a GPU" claim in the paper.

Usage:
    python 04_cpu_benchmark.py --models path/to/folder_with_model_pt_files
Writes results/table7_cpu_benchmark.csv
"""
import os, glob, time, math, argparse, platform
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

CONFIGS = {"sagT2": [1, 0, 0], "sagT2_sagT1": [1, 1, 0], "sagT2_axT2": [1, 0, 1], "all": [1, 1, 1]}


class LevelModel(nn.Module):           # identical architecture to 02_train.py
    def __init__(self, n_cond=5, n_cls=3, d=256):
        super().__init__()
        net = torchvision.models.resnet18(weights=None); net.fc = nn.Identity()
        self.enc = net
        self.proj = nn.Linear(512, d)
        self.series_emb = nn.Parameter(torch.zeros(3, 1, d))
        self.point_emb = nn.Parameter(torch.zeros(1, 5, d))
        self.query = nn.Parameter(torch.zeros(n_cond, d))
        self.head = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, n_cls))
                                   for _ in range(n_cond)])

    def forward(self, x, m):
        B, S, P, C, H, W = x.shape
        flat_m = m.view(B * S * P) > 0
        feats = torch.zeros(B * S * P, 512, dtype=x.dtype)
        if flat_m.any():
            feats[flat_m] = self.enc(x.view(B * S * P, C, H, W)[flat_m])
        t = self.proj(feats).view(B, S, P, -1) + self.series_emb + self.point_emb
        t = t.view(B, S * P, -1)
        att = torch.einsum("bnd,cd->bcn", t, self.query) / math.sqrt(t.shape[-1])
        att = att.masked_fill((m.view(B, 1, S * P) == 0), -1e4).softmax(-1)
        pooled = torch.einsum("bcn,bnd->bcd", att, t)
        return torch.stack([h(pooled[:, k]) for k, h in enumerate(self.head)], 1), att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = []
    for cfg, mask in CONFIGS.items():
        files = sorted(glob.glob(os.path.join(a.models, f"model_{cfg}_seed*.pt")))
        if not files:
            continue
        model = LevelModel()
        model.load_state_dict(torch.load(files[0], map_location="cpu"))
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        x = torch.randn(5, 3, 5, 3, 64, 64)                      # one patient = 5 levels
        m = torch.tensor(mask, dtype=torch.float32).view(1, 3, 1).expand(5, 3, 5).contiguous()
        with torch.no_grad():
            for _ in range(3):
                model(x, m)                                       # warm-up
            ts = []
            for _ in range(a.repeats):
                t0 = time.perf_counter(); model(x, m); ts.append(time.perf_counter() - t0)
        rows.append({"config": cfg, "n_seed_models_in_ensemble": len(files),
                     "parameters_millions": round(n_params / 1e6, 2),
                     "seconds_per_patient_single_model": round(float(np.median(ts)), 4),
                     "seconds_per_patient_ensemble": round(float(np.median(ts)) * len(files), 4),
                     "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(),
                     "torch": torch.__version__})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table7_cpu_benchmark.csv"), index=False)
    print("Saved", os.path.join(a.out, "table7_cpu_benchmark.csv"))


if __name__ == "__main__":
    main()
