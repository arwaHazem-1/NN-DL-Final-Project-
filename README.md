# Compact CNN for Brain Tumour MRI Classification

Deep Learning course project: we re-implement the compact CNN of a 2024 paper and apply it to a
different medical-imaging dataset.

| | |
|---|---|
| **Paper** | A.-A. Alonso-Ramírez *et al.*, "Malaria Cell Image Classification Using Compact Deep Learning Architectures on Jetson TX2", *Technologies*, 12(12):247, 2024. [doi:10.3390/technologies12120247](https://doi.org/10.3390/technologies12120247) · [authors' code](https://github.com/adanantonio07A/MalariaClassification_JetsonTX2) |
| **Course topic** | CNN |
| **Paper task / data** | Binary classification of blood-smear cell images (parasitized / uninfected), NIH malaria dataset, 27,558 images |
| **Our task / data** | 4-class classification of brain MRI slices (glioma / meningioma / no tumour / pituitary), [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Nickparvar, 2021), 7,200 images → 7,013 after removing duplicates |
| **Baseline** | MLP (course topic ANN) on the same split |

The full write-up is in [report/REPORT.md](report/REPORT.md). The slide plan is in
[report/PRESENTATION.md](report/PRESENTATION.md).

## Repository layout

```
src/config.py            paths, datasets, the paper's hyperparameters (edit here)
src/data.py              read original images -> remove duplicates -> split -> grayscale/64x64/[0,1]
src/models.py            the paper's 6 CNNs, MLP baseline, improved CNN (bonus)
src/train.py             train + evaluate ONE model (CLI), saves metrics/curves/confusion matrix
src/evaluate.py          metrics (accuracy, per-class P/R/F1, specificity, timing) and plots
src/summarize.py         gathers all runs into the report tables/figures (results/summary/)
src/plot_architecture.py block diagrams for the report
run_experiments.sh       every experiment, in order (stages 1-5)
notebooks/               the same pipeline as a Colab/Kaggle notebook
app/app.py               Gradio demo (bonus)
models/                  final trained weights used by the demo (seed 42)
results/                 split.csv, per-run metrics/curves, summary tables and figures
report/                  report, presentation plan, cover sheet, figures
```

## How to run

### 1. Install (Python 3.10–3.12)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 2. Get the data (original image files)

Brain Tumor MRI (required). Download the zip from Kaggle and unzip it so that you get
`data/brain_tumor_mri/Training/<class>/*.jpg` and `data/brain_tumor_mri/Testing/<class>/*.jpg`:

```bash
mkdir -p data && curl -L -o data/brain.zip https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset && unzip -q data/brain.zip -d data/brain_tumor_mri && rm data/brain.zip
```

Malaria (only for the bonus stage 4, ~350 MB), giving `data/malaria/cell_images/{Parasitized,Uninfected}/*.png`:

```bash
mkdir -p data/malaria && curl -L -o data/malaria/c.zip https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip && unzip -q data/malaria/c.zip -d data/malaria && rm data/malaria/c.zip
```

Arabic Handwritten Characters (AHCD, optional additional dataset). Download the two original
PNG archives from the [official dataset repository](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset)
and extract them with these exact directory names:

```bash
mkdir -p data/arabic_handwritten
curl -L -o data/arabic_handwritten/train.zip 'https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/raw/master/Train%20Images%2013440x32x32.zip'
curl -L -o data/arabic_handwritten/test.zip 'https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/raw/master/Test%20Images%203360x32x32.zip'
unzip -q data/arabic_handwritten/train.zip -d 'data/arabic_handwritten/Train Images 13440x 32x32'
unzip -q data/arabic_handwritten/test.zip -d 'data/arabic_handwritten/Test Images 3360x 32x32'
```

The loader reads the original PNG files and extracts the 1-based class number from each
filename; it does not use pre-made NumPy arrays.

### 3. Run

Everything (about 1.5 h on a laptop CPU for the brain dataset, plus about 1.5 h for the malaria bonus):

```bash
./run_experiments.sh
```

Or one stage at a time: `./run_experiments.sh 1` (the paper's 6 architectures, validation),
`2` (bonus model selection, validation), `3` (final test runs, 3 seeds), `4` (bonus, malaria).
For the Arabic dataset, run `./run_experiments.sh 5`.

A single model:

```bash
python src/train.py --model arch6 --dataset brain --seed 42 --test
```

Useful flags for live changes: `--epochs`, `--lr`, `--batch-size`, `--img-size`, `--model {arch1..arch6, mlp, improved, ...}`.
To change the number of filters of the paper model, edit `PAPER_ARCHS` in `src/models.py`.

Tables and figures:

```bash
python src/summarize.py
```

### 4. Demo

```bash
python app/app.py
```

Then open http://127.0.0.1:7860, upload an MRI slice and pick a model.

## Experimental protocol (short)

* **Preprocessing (paper):** grayscale → resize to 64×64 → divide by 255.
* **Duplicates:** 187 byte-identical files are removed before splitting (prevents train/test leakage).
* **Split:** the official `Testing/` folder (1,584 images) is the test set. `Training/` is split
  85/15 (stratified, seed 42) into train (4,614) and validation (815). The split is saved in
  `results/brain/split.csv`.
* **Training (paper):** Adam, lr 0.001, batch 32, 50 epochs, cross-entropy. The weights after the
  last epoch are used (no early stopping), as in the paper.
* **Model selection** uses the validation set only. The test set is evaluated once per final run (stages 3–5).
* **Seeds:** `tf.keras.utils.set_random_seed` + `enable_op_determinism`, so a run gives the same
  numbers every time on the same machine. Final models: seeds 42, 7 and 2024 (mean ± std reported).

## Results

Brain MRI test set (1,584 images), mean ± std over 3 seeds. Full tables: [results/summary/](results/summary/),
discussion: [report/REPORT.md](report/REPORT.md) §5–6.

| Model | Accuracy | Macro-F1 | Params |
|---|---|---|---|
| Paper, Arch6 on malaria (2 classes, 5-fold CV) | 97.72 | 97.75 | 222 k |
| **Ours, Arch6 (paper model) on brain MRI (4 classes)** | **90.99 ± 0.34** | **90.82 ± 0.36** | 222 k |
| Ours, MLP baseline | 83.23 ± 0.25 | 82.93 ± 0.23 | 1.08 M |
| Ours, Arch6 + augmentation (bonus) | 91.16 ± 0.36 | 90.90 ± 0.39 | 222 k |

* The paper's best architecture (64×64×64) is also the best of the six on our data (validation, §5.1).
* The CNN beats the MLP baseline by about 8 points. It is about 7 points below the paper, mainly
  because the task is harder (4 similar MRI classes, 64×64 input). See the report §6.
* Augmentation reduces overfitting and helps on validation, but its test gain (+0.17) is within
  seed noise, so we do not claim a significant improvement.
* Paper's own malaria data, same model and protocol: 93.97 ± 0.19 % (the paper's text says 93.1–94.3 %,
  its tables 97.72 %); with augmentation 95.27 ± 0.13 % (report §5.6).
* Arabic letters (AHCD, 28 classes, unseen writers): Arch6 89.32 ± 0.48 %, MLP 77.68 ± 0.18 %,
  Arch6 + augmentation without flips 92.61 ± 0.82 % (report §5.7). All 3 seeds.

![Confusion matrices](results/summary/confusion_brain.png)

## Team (row 27)

| ID | Member | Main part |
|---|---|---|
| 212300055 | أروى حازم عزت (leader) | paper, config, experiment runner, README |
| 212300121 | جنى خليل رفعت خليل | dataset, duplicates, split, preprocessing (`src/data.py`) |
| 212300473 | مهرائيل فارس ثابت | paper CNN architectures, diagrams (`src/models.py`) |
| 212300147 | دانية جهاد زكي عبدالله | training, seeds, metrics, curves (`src/train.py`, `src/evaluate.py`) |
| 212300003 | انطونيوس رافت فتحي | MLP baseline, bonus improvement, malaria, summary |
| 212300376 | محمد صابر محمد حسن | Arabic dataset, Gradio demo, notebook |

Every member commits their own part (see the report §7).
