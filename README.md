# PLO8 – Chest X-ray Classifier (DenseNet-121, NIH ChestX-ray14)

Code for PLO8 (Digital Research) of the King Abdulaziz University PhD Comprehensive Examination
"AI in Healthcare: Computer-Aided Diagnosis in Lung Radiology".

The model detects three findings on frontal chest X-rays: **Consolidation/Pneumonia**, **Pleural Effusion** and **Nodule/Mass**.
Data are split **by patient** (no patient appears in two splits), and each decision threshold is chosen on the
**validation** set only, then applied once to the test set.

## Main results (held-out test set: 1,216 images, 367 patients)

| Finding | Test positives | AUROC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|---|
| Consolidation / Pneumonia | 56 | 0.681 (0.604–0.752) | 0.643 | 0.579 |
| Pleural Effusion | 89 | 0.807 (0.763–0.852) | 0.640 | 0.769 |
| Nodule / Mass | 84 | 0.613 (0.554–0.674) | 0.536 | 0.639 |

Macro AUROC 0.700. Full numbers: `results/PLO8_metrics.json`.

## Data and licences

| Dataset | Source | Use here |
|---|---|---|
| NIH ChestX-ray14 (first 3 Parquet shards: 8,112 images, 2,477 patients) | Wang et al., CVPR 2017; Parquet mirror `timm/nih-chest-xray-14` on Hugging Face | Train / validation / test |
| Indiana University Open-I (1 shard, 745 frontal exams) | Demner-Fushman et al., JAMIA 2016; mirror `ykumards/open-i` | Optional external test |

Both datasets are public and de-identified, and no hospital data are included. I confirm that I followed each dataset's terms:

- **NIH ChestX-ray14:** the NIH places no restrictions on use, provided users link to the NIH download site (https://nihcc.app.box.com/v/ChestXray-NIHCC), cite Wang et al. (CVPR 2017) and acknowledge the NIH Clinical Center as the data provider. This repository does all three. Images were taken from the Hugging Face mirror `timm/nih-chest-xray-14`.
- **Open-I (Indiana University):** used only for non-commercial research and education, with Demner-Fushman et al. (JAMIA 2016) cited. No Open-I images are stored in this repository.

Acknowledgement: the NIH ChestX-ray14 data were provided by the NIH Clinical Center.
## Folder contents

```text
PLO8_cxr_classifier/
├── download_shards.py   # 1. downloads the NIH and Open-I Parquet shards
├── data_prep.py         # 2. labels + patient-level 70/15/15 split (fails if any patient overlaps)
├── model.py             # DenseNet-121 (ImageNet weights), dataset class, augmentation (no flips)
├── train.py             # 3. training, best epoch chosen on validation macro AUROC
├── evaluate.py          # 4. test metrics, 95% CIs, subgroups, PA-vs-AP difference test
├── gradcam.py           # 5. Grad-CAM for 10 test cases (5 correct, 5 errors)
├── external_eval.py     # 6. optional external test on Open-I
├── kaggle_reproduce.ipynb  # ready-made Kaggle notebook (Option A and B)
├── checkpoints/densenet121_cxr_best.pt   # trained weights (best epoch)
├── results/             # all numbers (JSON/CSV), including saved predictions
├── figures/             # figures created by the scripts
├── requirements.txt     # partial snapshot of library versions
└── LICENSE (MIT)
```

## How to reproduce

### Option A – check the reported numbers in 1 minute (no GPU, no download)
The trained model's predictions are saved in `results/`. From them, this recomputes every metric and confidence interval in the main results table, the ROC/confusion-matrix figure and the subgroup figure (the Grad-CAM and training-curve figures need Option B):
```bash
pip install -r requirements.txt
python evaluate.py
```

### Option B – full rerun from raw data (GPU recommended)
```bash
pip install -r requirements.txt
python download_shards.py     # about 1-2 GB download
python data_prep.py
python train.py               # about 20 min on an RTX 3060
python evaluate.py
python gradcam.py
python external_eval.py       # optional
pip freeze > requirements-lock.txt # records the exact library versions you used
├── requirements-lock.txt  
```

The same steps run on a free Kaggle GPU notebook (Internet must be switched on in the notebook settings).

## Reproducibility notes

- `SEED = 42` is fixed for Python, NumPy and PyTorch, and cuDNN is set to deterministic mode.
- GPU training is not bit-for-bit identical across different GPUs or library versions, so a full rerun (Option B)
  can differ slightly in the third decimal place. Option A reproduces the reported numbers exactly.
- The reported model was trained on one NVIDIA GeForce RTX 3060 Laptop GPU. The exact library versions of that training computer were not recorded. `requirements-lock.txt` is a partial snapshot of the computer on which the reported numbers were re-checked from the saved predictions (Python 3.14, PyTorch 2.12.0); it does not list every library the scripts use, so install from `requirements.txt`. `train.py` now saves the Python, PyTorch and torchvision versions in `results/PLO8_training_log.json` on every run.
## Method notes and limitations

- **Data subset:** only the first three Parquet shards were used (about 7% of NIH ChestX-ray14); they are not a random sample of the full dataset.
- **Labels:** NIH labels were text-mined from radiology reports and contain errors; the test set uses these labels, not radiologist review.
- **Grad-CAM cases:** for each case type, `gradcam.py` takes the most confident examples (highest probability for true and false positives, lowest for false negatives). They are illustrative, not random.
- **Blank Grad-CAM maps:** the two false-negative cases (#9 and #10) show no heat map. Grad-CAM keeps only image regions that push the score for the finding up; in these two images no region did (predicted probabilities 0.04 and 0.01), so the map is empty. This is expected behaviour, not a bug.
- **Open-I labels:** mapped by keyword from the MeSH/Problems fields (`map_openi_labels`): "granuloma" counts as Nodule/Mass, "infiltrate"/"airspace disease" as Consolidation/Pneumonia. External positives are few (37 / 33 / 102), so confidence intervals are wide.
- **PA vs. AP:** `evaluate.py` reports a bootstrap 95% CI for the PA-minus-AP AUROC difference (`pa_vs_ap_difference` in `results/PLO8_metrics.json`). Only Nodule/Mass showed a difference whose CI excludes zero.

## Citation of datasets

X. Wang et al., "ChestX-Ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases," CVPR 2017, doi: 10.1109/CVPR.2017.369.

D. Demner-Fushman et al., "Preparing a collection of radiology examinations for distribution and retrieval," JAMIA, vol. 23, no. 2, pp. 304–310, 2016, doi: 10.1093/jamia/ocv080.
