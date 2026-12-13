"""Central configuration: paths, datasets and the paper's hyperparameters.

Change a value here (e.g. LEARNING_RATE or EPOCHS) and every script picks it up.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------- datasets
# Each dataset is a folder of class sub-folders of image files.
DATASETS = {
    # NEW dataset (ours): Brain Tumor MRI, Kaggle (Nickparvar, 2021).
    # It ships with its own Training/ and Testing/ folders: we keep the official
    # Testing/ folder as our test set and carve a validation set out of Training/.
    "brain": {
        "root": DATA_DIR / "brain_tumor_mri",
        "train_dirs": ["Training"],
        "test_dirs": ["Testing"],
        "classes": ["glioma", "meningioma", "notumor", "pituitary"],
        "url": "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
    },
    # PAPER's dataset: NIH/NLM malaria cell images (used only for the bonus).
    # It has no official split, so we make a stratified 70/15/15 split.
    "malaria": {
        "root": DATA_DIR / "malaria" / "cell_images",
        "train_dirs": [""],
        "test_dirs": None,
        "classes": ["Uninfected", "Parasitized"],  # label 1 = parasitized, as in the paper's code
        "url": "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip",
    },
    # Additional Arabic image-classification dataset. The official archives contain
    # flat PNG folders; the final number in each filename is the 1-based class id.
    "arabic": {
        "root": DATA_DIR / "arabic_handwritten",
        "train_dirs": ["Train Images 13440x 32x32"],
        "test_dirs": ["Test Images 3360x 32x32"],
        "classes": [
            "alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal",
            "thal", "reh", "zain", "seen", "sheen", "sad", "dad", "tah",
            "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem",
            "noon", "heh", "waw", "yeh",
        ],
        "filename_label_offset": 1,
        "url": "https://github.com/mloey/Arabic-Handwritten-Characters-Dataset",
    },
}

# ---------------------------------------------------------------- split
VAL_FRACTION = 0.15   # brain: 15% of the official Training folder -> validation
TEST_FRACTION = 0.15  # malaria only (no official test folder)
SPLIT_SEED = 42       # the split is fixed for every experiment

# ---------------------------------------------------------------- paper hyperparameters
# Alonso-Ramirez et al., Technologies 2024, 12(12):247, Section 2.2
IMG_SIZE = 64          # images resized to 64x64
GRAYSCALE = True       # converted to grayscale, 1 channel
EPOCHS = 50            # paper text: 50 epochs
BATCH_SIZE = 32        # paper: 32
LEARNING_RATE = 1e-3   # paper: Adam, initial learning rate 0.001

SEEDS = [42, 7, 2024]  # 3 seeds for the bonus comparison
