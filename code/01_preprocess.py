# %% [markdown]
# # Step 1 — Preprocess LumbarDISC MRI into small crops (run on Kaggle, CPU only)
#
# **What this does:** for every patient and every disc level (L1/L2 … L5/S1) it cuts
# small image patches around the radiologists' marked points, from each of the three
# MRI sequences (Sagittal T2/STIR, Sagittal T1, Axial T2). Points marked on one
# sequence are mapped into the other sequences with DICOM geometry, so every
# sequence gets a view of every location. This turns ~30 GB of DICOM into ~1–2 GB.
#
# It also reads scanner vendor and field strength from the DICOM headers for the
# robustness analysis.
#
# **Kaggle settings:** Accelerator = None (CPU is enough; saves your GPU quota).
# Internet not needed. Expected run time: roughly 30–90 minutes.
#
# **Output (in /kaggle/working):** `crops.npy`, `index.csv`, `labels.npy`,
# `avail.npy`, `study_meta.csv`, `splits.csv`, `preprocess_log.txt`.
# Keep any Kaggle dataset you make from this output **Private** (RSNA terms forbid redistribution).

# %%
import os, sys, glob, time, json, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pydicom
from PIL import Image

warnings.filterwarnings("ignore")

# ---- Paths: change these only if you run somewhere other than Kaggle ----
DATA_DIR = os.environ.get(
    "LUMBAR_DATA", "/kaggle/input/rsna-2024-lumbar-spine-degenerative-classification")
OUT_DIR = os.environ.get("LUMBAR_OUT", "/kaggle/working")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Settings ----
CROP_PX = 64          # output patch size in pixels
CROP_MM_SAG = 48.0    # physical width of sagittal patches (mm)
CROP_MM_AX = 48.0     # physical width of axial patches (mm)
N_SLICES = 3          # centre slice +/- 1 neighbour, stacked as 3 channels
N_WORKERS = int(os.environ.get("LUMBAR_WORKERS", os.cpu_count() or 2))
MAX_STUDIES = int(os.environ.get("LUMBAR_MAX_STUDIES", "0"))  # 0 = all; set e.g. 20 for a quick trial
SEED = 2026

SERIES_TYPES = ["Sagittal T2/STIR", "Sagittal T1", "Axial T2"]          # axis 1 of crops
POINTS = ["canal", "left_foramen", "right_foramen",
          "left_subarticular", "right_subarticular"]                     # axis 2 of crops
CONDITIONS = ["spinal_canal_stenosis",
              "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing",
              "left_subarticular_stenosis", "right_subarticular_stenosis"]
COND_NAME_TO_KEY = {
    "Spinal Canal Stenosis": "spinal_canal_stenosis",
    "Left Neural Foraminal Narrowing": "left_neural_foraminal_narrowing",
    "Right Neural Foraminal Narrowing": "right_neural_foraminal_narrowing",
    "Left Subarticular Stenosis": "left_subarticular_stenosis",
    "Right Subarticular Stenosis": "right_subarticular_stenosis",
}
COND_TO_POINT = dict(zip(CONDITIONS, POINTS))
LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]
LEVEL_NAME_TO_KEY = {"L1/L2": "l1_l2", "L2/L3": "l2_l3", "L3/L4": "l3_l4",
                     "L4/L5": "l4_l5", "L5/S1": "l5_s1"}
GRADE_TO_INT = {"Normal/Mild": 0, "Moderate": 1, "Severe": 2}

# %% [markdown]
# ## DICOM geometry helpers
# A pixel (column x, row y) on a slice maps to a 3-D patient-space point (mm):
# `world = ImagePositionPatient + x*colSpacing*rowCosine + y*rowSpacing*colCosine`.
# The inverse lets us find the same anatomical point on another sequence.

# %%
def read_series_geometry(series_dir):
    """Read headers (no pixels) of every slice in a series. Returns a list of dicts."""
    slices = []
    for f in glob.glob(os.path.join(series_dir, "*.dcm")):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            iop = np.array(ds.ImageOrientationPatient, dtype=float)
            r, c = iop[:3], iop[3:]
            n = np.cross(r, c)
            slices.append(dict(
                path=f,
                inst=int(ds.InstanceNumber),
                ipp=np.array(ds.ImagePositionPatient, dtype=float),
                r=r, c=c, n=n / (np.linalg.norm(n) + 1e-9),
                ps=np.array(ds.PixelSpacing, dtype=float),   # [row spacing, col spacing]
                rows=int(ds.Rows), cols=int(ds.Columns),
                thick=float(getattr(ds, "SliceThickness", 4.0) or 4.0),
                manufacturer=str(getattr(ds, "Manufacturer", "") or ""),
                model=str(getattr(ds, "ManufacturerModelName", "") or ""),
                field=getattr(ds, "MagneticFieldStrength", None),
            ))
        except Exception:
            continue
    return slices


def pixel_to_world(sl, x, y):
    return sl["ipp"] + sl["r"] * (x * sl["ps"][1]) + sl["c"] * (y * sl["ps"][0])


def world_to_slice(slices, w):
    """Nearest slice to world point w and the in-plane pixel position on it.
    Returns (slice_index, x, y, distance_mm) or None."""
    best = None
    for i, sl in enumerate(slices):
        d = abs(np.dot(w - sl["ipp"], sl["n"]))
        if best is None or d < best[3]:
            v = w - sl["ipp"]
            x = np.dot(v, sl["r"]) / sl["ps"][1]
            y = np.dot(v, sl["c"]) / sl["ps"][0]
            best = (i, x, y, d)
    return best


def neighbours(slices, i, k=N_SLICES):
    """Indices of slice i and its nearest parallel neighbours, ordered along the normal."""
    ref = slices[i]
    same = [j for j, s in enumerate(slices) if np.dot(s["n"], ref["n"]) > 0.99]
    same.sort(key=lambda j: np.dot(slices[j]["ipp"], ref["n"]))
    pos = same.index(i)
    half = k // 2
    out = []
    for o in range(-half, half + 1):
        out.append(same[min(max(pos + o, 0), len(same) - 1)])
    return out


_pix_cache = {}
def load_slice_uint8(path):
    """Load a slice, scale intensities to 0-255 using its 1st-99th percentiles."""
    if path in _pix_cache:
        return _pix_cache[path]
    arr = pydicom.dcmread(path).pixel_array.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1) * 255
    out = arr.astype(np.uint8)
    if len(_pix_cache) > 64:
        _pix_cache.clear()
    _pix_cache[path] = out
    return out


def crop_patch(img, x, y, ps_xy, crop_mm, out_px=CROP_PX):
    """Crop a crop_mm x crop_mm square centred at (x, y) and resize to out_px."""
    half_x = int(round(crop_mm / 2 / ps_xy[1]))
    half_y = int(round(crop_mm / 2 / ps_xy[0]))
    xi, yi = int(round(x)), int(round(y))
    pad = max(half_x, half_y) + 2
    padded = np.pad(img, pad, mode="constant")
    sub = padded[yi - half_y + pad: yi + half_y + pad, xi - half_x + pad: xi + half_x + pad]
    if sub.size == 0:
        return np.zeros((out_px, out_px), np.uint8)
    return np.asarray(Image.fromarray(sub).resize((out_px, out_px), Image.BILINEAR))

# %% [markdown]
# ## Per-study processing

# %%
def process_study(args):
    study_id, series_df, coords_df = args
    log = []
    # 1) pick one series per type: prefer the one that carries annotations
    series_geo = {}
    meta = dict(study_id=study_id, manufacturer="", model="", field_strength=np.nan)
    for stype in SERIES_TYPES:
        cand = series_df[series_df.series_description == stype].series_id.tolist()
        if not cand:
            continue
        annotated = [s for s in cand if s in set(coords_df.series_id)]
        sid = (annotated or cand)[0]
        geo = read_series_geometry(os.path.join(DATA_DIR, "train_images", str(study_id), str(sid)))
        if not geo:
            log.append(f"{study_id}: empty series {sid}")
            continue
        series_geo[stype] = (sid, geo)
        if not meta["manufacturer"]:
            meta["manufacturer"] = geo[0]["manufacturer"]
            meta["model"] = geo[0]["model"]
            try:
                meta["field_strength"] = float(geo[0]["field"])
            except (TypeError, ValueError):
                pass

    # 2) annotated world points per level
    world = {lv: {} for lv in LEVELS}
    for _, row in coords_df.iterrows():
        cond = COND_NAME_TO_KEY.get(row.condition)
        lv = LEVEL_NAME_TO_KEY.get(row.level)
        if cond is None or lv is None:
            continue
        hit = None
        for stype, (sid, geo) in series_geo.items():
            if sid == row.series_id:
                for sl in geo:
                    if sl["inst"] == int(row.instance_number):
                        hit = sl
                        break
        if hit is None:
            continue
        world[lv][COND_TO_POINT[cond]] = pixel_to_world(hit, row.x, row.y)
    # canal point fallback: midpoint of left/right subarticular points
    for lv in LEVELS:
        w = world[lv]
        if "canal" not in w and "left_subarticular" in w and "right_subarticular" in w:
            w["canal"] = (w["left_subarticular"] + w["right_subarticular"]) / 2

    # 3) crops: [level, series, point, slice, H, W]
    crops = np.zeros((len(LEVELS), len(SERIES_TYPES), len(POINTS), N_SLICES, CROP_PX, CROP_PX), np.uint8)
    avail = np.zeros((len(LEVELS), len(SERIES_TYPES), len(POINTS)), np.uint8)
    for li, lv in enumerate(LEVELS):
        for si, stype in enumerate(SERIES_TYPES):
            if stype not in series_geo:
                continue
            _, geo = series_geo[stype]
            spacing = np.median([s["thick"] for s in geo])
            max_dist = float(np.clip(1.5 * spacing, 4.0, 10.0))
            for pi, pname in enumerate(POINTS):
                if pname not in world[lv]:
                    continue
                res = world_to_slice(geo, world[lv][pname])
                if res is None:
                    continue
                i, x, y, d = res
                sl = geo[i]
                if d > max_dist or not (0 <= x < sl["cols"] and 0 <= y < sl["rows"]):
                    continue
                crop_mm = CROP_MM_AX if stype == "Axial T2" else CROP_MM_SAG
                try:
                    for k, j in enumerate(neighbours(geo, i)):
                        img = load_slice_uint8(geo[j]["path"])
                        crops[li, si, pi, k] = crop_patch(img, x, y, geo[j]["ps"], crop_mm)
                    avail[li, si, pi] = 1
                except Exception as e:
                    log.append(f"{study_id} {lv} {stype} {pname}: {e}")
    _pix_cache.clear()
    return study_id, crops, avail, meta, log

# %% [markdown]
# ## Run over all studies

# %%
def main():
    t0 = time.time()
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    coords = pd.read_csv(os.path.join(DATA_DIR, "train_label_coordinates.csv"))
    series = pd.read_csv(os.path.join(DATA_DIR, "train_series_descriptions.csv"))
    study_ids = sorted(train.study_id.unique().tolist())
    if MAX_STUDIES:
        study_ids = study_ids[:MAX_STUDIES]
    print(f"{len(study_ids)} studies, {N_WORKERS} workers")

    jobs = [(s, series[series.study_id == s], coords[coords.study_id == s]) for s in study_ids]
    n = len(study_ids)
    crops_mm = np.lib.format.open_memmap(
        os.path.join(OUT_DIR, "crops.npy"), mode="w+", dtype=np.uint8,
        shape=(n * len(LEVELS), len(SERIES_TYPES), len(POINTS), N_SLICES, CROP_PX, CROP_PX))
    avail_all = np.zeros((n * len(LEVELS), len(SERIES_TYPES), len(POINTS)), np.uint8)
    pos = {s: i for i, s in enumerate(study_ids)}
    metas, logs = [], []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for k, (sid, crops, avail, meta, log) in enumerate(ex.map(process_study, jobs, chunksize=2)):
            i = pos[sid] * len(LEVELS)
            crops_mm[i:i + len(LEVELS)] = crops
            avail_all[i:i + len(LEVELS)] = avail
            metas.append(meta); logs.extend(log)
            if (k + 1) % 50 == 0 or k + 1 == n:
                print(f"  {k+1}/{n} studies  ({(time.time()-t0)/60:.1f} min)", flush=True)
    crops_mm.flush()

    # index + labels (rows = study x level)
    idx = pd.DataFrame([(s, lv) for s in study_ids for lv in LEVELS], columns=["study_id", "level"])
    tr = train.set_index("study_id")
    labels = np.full((len(idx), len(CONDITIONS)), -1, np.int64)
    for r, (s, lv) in enumerate(zip(idx.study_id, idx.level)):
        for c, cond in enumerate(CONDITIONS):
            col = f"{cond}_{lv}"
            if col in tr.columns:
                v = tr.at[s, col]
                if isinstance(v, str) and v in GRADE_TO_INT:
                    labels[r, c] = GRADE_TO_INT[v]
    idx.to_csv(os.path.join(OUT_DIR, "index.csv"), index=False)
    np.save(os.path.join(OUT_DIR, "labels.npy"), labels)
    np.save(os.path.join(OUT_DIR, "avail.npy"), avail_all)
    meta_df = pd.DataFrame(metas).sort_values("study_id")
    meta_df.to_csv(os.path.join(OUT_DIR, "study_meta.csv"), index=False)

    # patient-level split, stratified by "any severe": 60% train / 10% val / 10% calibration / 20% test
    any_sev = (labels.reshape(n, len(LEVELS), -1) == 2).any(axis=(1, 2))
    rng = np.random.default_rng(SEED)
    split = np.empty(n, dtype=object)
    for flag in (True, False):
        ids = np.where(any_sev == flag)[0]
        rng.shuffle(ids)
        a, b, c = int(.6 * len(ids)), int(.7 * len(ids)), int(.8 * len(ids))
        split[ids[:a]] = "train"; split[ids[a:b]] = "val"
        split[ids[b:c]] = "cal"; split[ids[c:]] = "test"
    pd.DataFrame({"study_id": study_ids, "split": split}).to_csv(
        os.path.join(OUT_DIR, "splits.csv"), index=False)

    with open(os.path.join(OUT_DIR, "preprocess_log.txt"), "w") as f:
        f.write("\n".join(logs))
    cov = avail_all.reshape(-1, len(SERIES_TYPES), len(POINTS)).mean(0)
    print("\nFraction of level-crops available (rows = series, cols = points):")
    print(pd.DataFrame(cov, index=SERIES_TYPES, columns=POINTS).round(3))
    print("\nScanner vendors:\n", meta_df.manufacturer.value_counts().head(10))
    print("\nField strength:\n", meta_df.field_strength.value_counts().head(10))
    print(f"\nDone in {(time.time()-t0)/60:.1f} min. Warnings logged: {len(logs)}")

if __name__ == "__main__":
    main()
