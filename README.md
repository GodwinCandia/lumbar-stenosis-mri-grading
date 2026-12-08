# Sequence-efficient deep learning for grading lumbar spinal stenosis on MRI

Analysis code for the manuscript *"Sequence-efficient deep learning for grading lumbar spinal stenosis on MRI: triage performance, calibration and CPU-only inference on a multinational public dataset"*.

The code trains a compact ResNet-18 attention model to grade spinal canal, neural foraminal and subarticular stenosis (Normal/Mild, Moderate, Severe) at five lumbar levels, and compares four MRI input configurations: sagittal T2 only, sagittal T2 + sagittal T1, sagittal T2 + axial T2, and all three sequences. It also evaluates patient-level triage, calibration (temperature scaling), split-conformal prediction sets, robustness to slice thickness and pixel spacing, and CPU-only inference time.

**No data, images, derived patches or trained weights are included in this repository.**

## Data

The study uses the public RSNA Lumbar Degenerative Imaging Spine Classification (LumbarDISC) dataset, available from:

- Kaggle: https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification
- RSNA Medical Imaging Resource for AI (MIRA): https://mira.rsna.org/dataset/6

Each user must obtain the data directly from these sources and accept their terms. In line with the RSNA Research Use Agreement, this repository does not redistribute any images, derived image data or annotations. Keep any Kaggle datasets you create from intermediate outputs **private**.

## Pipeline

| Step | Script | Where it runs | What it does |
|---|---|---|---|
| 1 | `code/01_preprocess.py` | Kaggle notebook, CPU | Reads DICOMs, maps annotated level coordinates across sequences, extracts image patches, writes patient-level splits and acquisition metadata |
| 2 | `code/02_train.py` | Kaggle notebook, GPU (or local CPU, slower) | Trains 4 input configurations × 3 seeds; writes predictions, attention weights and model checkpoints |
| 3 | `code/03_evaluate.py` | Local, CPU | Discrimination, agreement, triage, calibration and conformal analyses with patient-level bootstrap CIs |
| 4 | `code/04_cpu_benchmark.py` | Local, CPU | Inference time per patient |
| 5 | `code/05_acquisition_subgroups.py` | Local, CPU | Robustness by sagittal T2 slice thickness and in-plane pixel spacing |

Scripts 1 and 2 use `# %%` cell markers and can be pasted into Kaggle notebooks cell by cell, or imported as notebooks.

### Running on Kaggle (steps 1–2)

1. Create a notebook attached to the competition data.
2. Step 1: Accelerator = None. Paste `01_preprocess.py` and run all. Save the output as a **private** Kaggle dataset.
3. Step 2: Accelerator = GPU, Internet = On. Add the step 1 output as input, paste `02_train.py` and use *Save & Run All (Commit)*.
4. Download the output (`preds_*.csv`, `attention_*.csv`, `model_*.pt`, `study_meta.csv`).

### Running locally (steps 3–5)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 code/03_evaluate.py --preds kaggle_out --meta kaggle_out/study_meta.csv --out results
python3 code/04_cpu_benchmark.py --models kaggle_out --out results --threads 4
python3 code/05_acquisition_subgroups.py --preds kaggle_out --acq kaggle_out/acq_meta.csv --out results
```

Reported inference times were measured on a 13-inch MacBook Pro (2018; 2.3 GHz quad-core Intel Core i5, 8 GB RAM) with four CPU threads and no GPU.

## Important limitation

Patches are centred on the expert-annotated level coordinates supplied with the dataset. The code therefore measures grading *given* the level; it does not include an automatic level localiser and cannot grade an unannotated examination end to end.

## Intended use

Research use only. The models have not been validated for clinical decision-making.

## Licence

Code is released under the MIT Licence (see `LICENSE`). The licence covers the code only, not the RSNA data.
