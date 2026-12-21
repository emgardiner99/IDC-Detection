# Does a Neural Network Beat Raw Pixels at Spotting Invasive Breast Cancer?

**Team:** Eric Gardiner · **Track:** Images · CSci 357, Techniques in Data Science, Fall 2026

**Result in one sentence:** "Trained on 4,000 patches from unseen patients, the CNN reached 86.3% accuracy and 0.921 ROC-ACU (recall) vs. the logistic-regression baseline's 0.894% trained on color features, finding 42 more cancer patches in 65s instead of 5s.

**Video:** https://bit.ly/4jQAmNx
**Report:** https://github.com/emgardiner99/IDC-Detection/blob/main/report.pdf
---

## The question

Given a 50×50-pixel microscope patch of breast tissue, can we tell whether it contains
**invasive ductal carcinoma (IDC)**, and does a neural network do meaningfully better than
logistic regression on raw pixels?

- **Baseline (based on first half of the course):** logistic regression on (A) the 7,500 raw pixel values
  or (B) 30 hand-made color features. The better one on the validation set is kept.
- **Network (second half):** (1) a small CNN trained from scratch (TinyVGG-style, from Lectures 14 & 16),
  trained twice: plain, then with augmentation + dropout + early stopping; and (2) a pretrained
  **ResNet-18** used as a frozen feature extractor with a new head (Lecture 17). The best on the
  validation set is kept.
- Both chosen models are evaluated **once** on the same held-out test set.

## Data

[Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)
(Kaggle, Paul Mooney), originally from Cruz-Roa et al., 2014 / Janowczyk & Madabhushi, 2016:
277,524 RGB patches (50×50) from 162 whole-mount slides, labeled IDC-negative (0) or IDC-positive (1).

**Download** (≈3 GB zipped) with any of:

```bash
# Option A: Kaggle CLI (needs a free Kaggle account + API token in ~/.kaggle/kaggle.json)
pip install kaggle
kaggle datasets download -d paultimothymooney/breast-histopathology-images -p data --unzip
```
Option B: click **Download** on the Kaggle page and unzip into `data/breast-histopathology-images/`.

Expected layout:

```
data/breast-histopathology-images/
    10253/0/10253_idx5_x1001_y1001_class0.png
    10253/1/...
    ...
```

The Kaggle zip contains every patch twice (once more under `IDC_regular_ps50_idx5/`);
`src/prepare.py` removes the duplicates by filename.

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py --quick     # test, ~5 min on a CPU: 2 epochs per network
python run_all.py             # full  run
```

Or step by step:

| Step | Command | Usage |
|---|---|---|
| 1 | `python -m src.prepare` | index all images, split **by patient** 70/15/15 (seed 42), sample 20k/4k/4k patches, cache them |
| 2 | `python -m src.eda` | EDA figures (examples, class balance, patients, color, slide reconstructions) |
| 3 | `python -m src.baseline` | logistic regression, raw pixels vs. color features, chosen on validation |
| 4 | `python -m src.train_cnn` | CNN from scratch: plain run, then augmentation + dropout + early stopping |
| 5 | `python -m src.train_resnet` | ResNet-18 (ImageNet) feature extraction + new PyTorch head |
| 6 | `python -m src.evaluate` | pick each model on validation, test both **once**, all result figures + tables |
| 7 | `python -m src.predict --random-test 8` | live demo (also takes image paths or `--tiles big_image.jpg`) |

Every figure and table in the report is written by the code to `figures/` and `results/`.

**Training time:** the full pipeline runs in about 3.3 minutes on a MacBook Pro (Apple GPU, mps). The final CNN trains in 65 s, versus about 5 s for the baseline.
Trained weights are saved to `models/` and are not committed.

## Reusing this pipeline on another dataset

All dataset-specific settings live in `config.yaml`: folder, filename pattern
(which captures the patient/group id, position and label), class names, image size and
split sizes. A different labeled image dataset with a group id in its filenames needs a new
`config.yaml`, not new code.

## Project layout

```
config.yaml          all dataset and training settings
run_all.py           runs steps 1-6
src/prepare.py       indexing, patient-level split, caching
src/eda.py           EDA plots
src/baseline.py      logistic regression baselines
src/nets.py          CNN, augmentation, training loop, early stopping
src/train_cnn.py     CNN experiments
src/train_resnet.py  ResNet-18 feature extraction + head
src/evaluate.py      model choice on validation, one test evaluation, figures, tables
src/predict.py       demo on new images
src/predictors.py    load any saved model as a predict function
```

## Responsible use

Research exercise only, **not a diagnostic tool**. The slides come from two institutions and
one scanner setup; the model may not transfer to other hospitals, stains or patient groups.

## AI use
I used Claude as an assistant on this project. It helped write and debug the Python pipeline, helped examine my code and methods. However, I chose the dataset and the research question, ran all training on my own laptop, fixed the errors that came up when running it on my machine, and reviewed and approved all results and writing. All numbers come from my own run.

## References

- Cruz-Roa et al. (2014), *Automatic detection of invasive ductal carcinoma in whole slide images
  with convolutional neural networks*, SPIE Medical Imaging.
- Janowczyk & Madabhushi (2016), *Deep learning for digital pathology image analysis*, J. Pathology Informatics.
- He et al. (2016), *Deep Residual Learning for Image Recognition* (ResNet); weights from `torchvision`.
- Course lecture notes, CSCI 357 Fall 2026 (Lectures 14, 16, 17).
