
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "crop_fertilizer_recommendation_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "splits"

RANDOM_STATE = 42


# ==========================================
# 2. FEATURES AND TARGETS
# ==========================================

CROP_FEATURES = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]

FERTILIZER_FEATURES = [
    "label",
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]


# ==========================================
# 3. MAIN FUNCTION
# ==========================================

def main():

    print("\nPreparing dataset splits...\n")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required = (
        CROP_FEATURES + ["label", "fertilizer"]
    )

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Assign original source row IDs
    df.insert(
        0,
        "source_row_id",
        range(1, len(df) + 1)
    )

    print("Original records:", len(df))

    # ======================================
    # 4. CREATE TRAINING SET
    # ======================================

    train_df, remaining_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    # ======================================
    # 5. CREATE VALIDATION AND TEST SETS
    # ======================================

    validation_df, test_df = train_test_split(
        remaining_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=remaining_df["label"]
    )

    splits = {
        "train": train_df.copy(),
        "validation": validation_df.copy(),
        "test": test_df.copy()
    }

    # ======================================
    # 6. VERIFY SPLIT INTEGRITY
    # ======================================

    train_ids = set(
        splits["train"]["source_row_id"]
    )

    validation_ids = set(
        splits["validation"]["source_row_id"]
    )

    test_ids = set(
        splits["test"]["source_row_id"]
    )

    assert not (train_ids & validation_ids)
    assert not (train_ids & test_ids)
    assert not (validation_ids & test_ids)

    assert len(
        train_ids | validation_ids | test_ids
    ) == len(df)

    print("\nSplit integrity verified.")
    print("No overlapping records.")

    # ======================================
    # 7. CREATE OUTPUT DIRECTORIES
    # ======================================

    crop_dir = OUTPUT_DIR / "crop"
    fertilizer_dir = OUTPUT_DIR / "fertilizer"

    crop_dir.mkdir(parents=True, exist_ok=True)
    fertilizer_dir.mkdir(parents=True, exist_ok=True)

    crop_columns = (
        ["source_row_id"]
        + CROP_FEATURES
        + ["label"]
    )

    fertilizer_columns = (
        ["source_row_id"]
        + FERTILIZER_FEATURES
        + ["fertilizer"]
    )

    # ======================================
    # 8. SAVE TASK-SPECIFIC CSV FILES
    # ======================================

    for name, split_df in splits.items():

        split_df = split_df.sort_values(
            "source_row_id"
        )

        split_df[crop_columns].to_csv(
            crop_dir / f"{name}.csv",
            index=False
        )

        split_df[fertilizer_columns].to_csv(
            fertilizer_dir / f"{name}.csv",
            index=False
        )

    # ======================================
    # 9. DISPLAY RECORD COUNTS
    # ======================================

    print("\nRECORD COUNTS")
    print("-" * 40)

    for name, split_df in splits.items():
        print(f"{name:15} {len(split_df)}")

    print("Total:         ", len(df))

    # ======================================
    # 10. DISPLAY CROP DISTRIBUTION
    # ======================================

    print("\nCROP DISTRIBUTION")

    for name, split_df in splits.items():

        print(f"\n{name.upper()}")

        print(
            split_df["label"]
            .value_counts()
            .sort_index()
            .to_string()
        )

    # ======================================
    # 11. DISPLAY FERTILIZER DISTRIBUTION
    # ======================================

    print("\nFERTILIZER DISTRIBUTION")

    for name, split_df in splits.items():

        print(f"\n{name.upper()}")

        print(
            split_df["fertilizer"]
            .value_counts()
            .sort_index()
            .to_string()
        )

    # ======================================
    # 12. SAVE MANIFEST
    # ======================================

    manifest = [
        "AGRICULTURE DATASET SPLIT MANIFEST",
        "=" * 50,
        f"Dataset: {DATA_FILE.name}",
        f"Total records: {len(df)}",
        f"Random state: {RANDOM_STATE}",
        "Split ratio: 70/15/15",
        "Stratification: crop label",
        "",
        "CROP TASK:",
        "Inputs: N, P, K, temperature, humidity, ph, rainfall",
        "Target: label",
        "",
        "FERTILIZER TASK:",
        "Inputs: crop label, N, P, K, temperature, humidity, ph, rainfall",
        "Target: fertilizer",
        "",
        "The same source-row partitions are used for both tasks.",
        "N_status, P_status and K_status are excluded from inputs.",
        "Test records must not be used for training or prompt optimisation.",
        "",
        "ROW COUNTS:"
    ]

    for name, split_df in splits.items():
        manifest.append(
            f"{name}: {len(split_df)}"
        )

    (OUTPUT_DIR / "split_manifest.txt").write_text(
        "\n".join(manifest),
        encoding="utf-8"
    )

    print("\nSplits created successfully!")
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
