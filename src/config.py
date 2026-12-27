"""Project paths, label mappings, and leakage-free configuration constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

METADATA_CSV = RAW_DATA_DIR / "HAM10000_metadata.csv"
IMAGE_DIRS = [
    RAW_DATA_DIR / "ISIC2018_Task3_Training_Input",
    RAW_DATA_DIR / "HAM10000_images_part_1",
    RAW_DATA_DIR / "HAM10000_images_part_2",
]
SPLITS_CSV = PROCESSED_DATA_DIR / "splits.csv"
HANDCRAFTED_FEATURES_CSV = PROCESSED_DATA_DIR / "handcrafted_features.csv"
BASELINE_RESULTS_CSV = OUTPUTS_DIR / "baseline_results.csv"

RANDOM_SEED = 42
N_FOLDS = 5

# Sorted deterministically so label indices 0..6 are reproducible across runs.
CLASS_NAMES: dict[str, str] = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}
LABEL_CODES: list[str] = sorted(CLASS_NAMES.keys())
LABEL_TO_IDX: dict[str, int] = {code: idx for idx, code in enumerate(LABEL_CODES)}
IDX_TO_LABEL: dict[int, str] = {idx: code for code, idx in LABEL_TO_IDX.items()}
MELANOMA_CLASS = "mel"
MELANOMA_IDX = LABEL_TO_IDX[MELANOMA_CLASS]

# `dx_type` (diagnostic confirmation method such as follow_up or histo) is
# deliberately excluded because it reflects post-diagnosis clinical workflow
# and introduces severe target leakage.
CLINICAL_NUMERIC_FEATURES: list[str] = ["age"]
CLINICAL_CATEGORICAL_FEATURES: list[str] = ["sex", "localization"]
CLINICAL_FEATURES: list[str] = (
    CLINICAL_NUMERIC_FEATURES + CLINICAL_CATEGORICAL_FEATURES
)

IMAGE_SIZE = (224, 224)
