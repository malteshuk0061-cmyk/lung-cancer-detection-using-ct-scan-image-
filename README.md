# Lung Cancer CT Slice Classification

Mini project (now): classify a chest CT slice as **normal**, **benign** or **malignant** using transfer learning, with honest evaluation and Grad-CAM explanations.

Major project (next year): extend the same code to **nodule detection on LUNA16 / LIDC-IDRI** (3D CT volumes), add a 3D model and a deployed web app.

> **Research prototype. Not a medical device. Not for diagnosis.**

---

## 1. Project structure

```
lung_cancer_ct_project/
├── README.md              this file: structure, run order, limits
├── requirements.txt       Python packages
├── config.py              all paths, hyperparameters and class names (edit here)
├── data/
│   ├── README.md          where the dataset goes and the exact folder names
│   ├── raw/               the three class folders from the dataset (not in git)
│   └── patient_map.csv    optional: filename,patient_id (enables patient-grouped split)
├── src/
│   ├── data.py            step 1: find images, labels, patient IDs, honest splits
│   ├── model.py           step 2: transfer-learning models, input pipeline
│   ├── train.py           step 3: train (head, then fine-tune), save best model, test it
│   ├── evaluate.py        step 4: precision, recall, F1, confusion matrix, ROC-AUC, summary
│   ├── gradcam.py         step 5: Grad-CAM heatmaps (where the model looked)
│   └── predict.py         step 6: predict one slice, with a low-confidence flag
├── app/
│   └── app.py             step 7: Streamlit demo (upload, predict, heatmap, disclaimer)
├── tests/
│   └── test_data.py       checks for the data and split code (no dataset needed)
├── models/                saved checkpoints, one per model and seed (created by train)
└── results/               splits, predictions, metrics, confusion matrices, summary.csv
```

## 2. What each step does, in order

| Step | File | Input | Output | Why it matters |
|---|---|---|---|---|
| 1. Data | `src/data.py` | class folders | manifest + split column | Avoids leakage. Grouped by patient when IDs exist |
| 2. Model | `src/model.py` | backbone name | ResNet50 / EfficientNet / DenseNet + head | Transfer learning from ImageNet |
| 3. Train | `src/train.py` | manifest, config | `models/*.keras`, `results/history_*.json` | Head first, then fine-tune. Class weights for benign |
| 4. Evaluate | `src/evaluate.py` | test split | `results/metrics_*.json`, confusion PNG | Per-class recall, not accuracy alone |
| 5. Explain | `src/gradcam.py` | model + image | heatmap overlay | Checks the model looks at the lung, not labels or borders |
| 6. Predict | `src/predict.py` | one image | label, probabilities, low-confidence flag | Used by the app and for single-image checks |
| 7. Demo | `app/app.py` | upload | result page | Working application for the college demo |

## 3. How to run

### Option A: Google Colab (recommended, free GPU)

```python
# Cell 1: get the code and install packages
!git clone <your-repo-url> lung_cancer_ct_project    # or upload the folder
%cd lung_cancer_ct_project
!pip install -q -r requirements.txt

# Cell 2: put the dataset in data/raw/ (see data/README.md), then run
!python -m src.train --backbone resnet50 --seed 42
!python -m src.train --backbone resnet50 --seed 7
!python -m src.train --backbone resnet50 --seed 2024
!python -m src.evaluate                       # prints mean and spread across seeds
```

Repeat with `--backbone efficientnetb0` and `--backbone densenet121` to compare models with the same seeds.

### Option B: local machine

```bash
pip install -r requirements.txt
python -m pytest -q                            # data tests, no dataset needed
python -m src.train --backbone resnet50 --seed 42
streamlit run app/app.py                       # demo at http://localhost:8501
```

### Useful switches

| Want | Do |
|---|---|
| Faster run, no fine-tuning | `python -m src.train --backbone resnet50 --seed 42 --no-finetune` |
| Data somewhere else | `LC_DATA_DIR=/path/to/folder python -m src.train ...` |
| Patient-grouped split | create `data/patient_map.csv` with columns `filename,patient_id` |
| Predict one image | `python -m src.predict path/to/slice.jpg --model models/resnet50_seed42.keras` |

## 4. Evaluation rules (keep these in the report)

1. Report **per-class precision, recall and F1**, the **confusion matrix**, and **macro ROC-AUC**. Do not report accuracy alone.
2. Run each model with **3 seeds** and report mean and standard deviation (`results/summary.csv`).
3. Say which split was used. `split_mode` in every result file is either `patient_grouped` or `slice_level`.
4. A `slice_level` result can be inflated if one patient's slices fall in both train and test. Say so in the limitations.
5. Test the model on a **second dataset** before claiming it generalises (planned for the major).

## 5. Known limits

- The IQ-OTH/NCCD dataset has 110 patients and roughly 11 slices per patient in the copy checked. Slice-level results overstate performance.
- The class folder is named `Bengin cases` in the download. `config.py` uses that exact spelling.
- The data is one hospital and one scanner. Results may not transfer to other scanners or populations.
- Images are stored as RGB, but CT is greyscale. The three channels are probably copies.
- Pretrained weights need internet on first run. Colab has it.
- No clinical validation has been done.

## 6. Mapping to a college report

| Report section | Where the content comes from |
|---|---|
| Problem and motivation | Lung cancer resource guide PDF (sections 1 and 2) |
| Dataset | `data/README.md`, the counts from `results/splits_*.csv` |
| Method | `src/model.py`, `src/train.py`, `config.py` |
| Results | `results/summary.csv`, `results/confusion_*.png`, `results/metrics_*.json` |
| Explainability | Grad-CAM examples from `src/gradcam.py` |
| Limitations | section 5 above |
| Demo | `app/app.py` screenshot |
| Future work | major roadmap: LUNA16 nodule detection, 3D model, second-dataset test |
