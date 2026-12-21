
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "crop_fertilizer_recommendation_dataset.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. EXPECTED DATASET COLUMNS
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall",
    "label", "fertilizer",
    "N_status", "P_status", "K_status",
    "recommendation_note"
]

NUMERIC_COLUMNS = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]


# --------------------------------------------------
# 3. MAIN ANALYSIS FUNCTION
# --------------------------------------------------

def main():

    print("\nStarting Agricultural Dataset Analysis...\n")

    # Check whether the CSV exists
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Please check the CSV location and filename."
        )

    # Load dataset
    df = pd.read_csv(DATA_FILE)

    print("Dataset loaded successfully!")

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    report = []

    report.append("AGRICULTURE DATASET ANALYSIS REPORT")
    report.append("=" * 60)

    report.append(f"Dataset file: {DATA_FILE.name}")
    report.append(f"Total records: {len(df)}")
    report.append(f"Total columns: {len(df.columns)}")

    report.append(
        f"Duplicate rows: {df.duplicated().sum()}"
    )

    report.append("")

    # --------------------------------------------------
    # 4. COLUMN INFORMATION
    # --------------------------------------------------

    report.append("COLUMN INFORMATION")
    report.append("-" * 60)

    report.append(df.dtypes.astype(str).to_string())

    report.append("")

    # --------------------------------------------------
    # 5. MISSING VALUES
    # --------------------------------------------------

    report.append("MISSING VALUES")
    report.append("-" * 60)

    report.append(df.isnull().sum().to_string())

    report.append("")

    # --------------------------------------------------
    # 6. NUMERICAL STATISTICS
    # --------------------------------------------------

    report.append("NUMERICAL STATISTICS")
    report.append("-" * 60)

    numerical_summary = (
        df[NUMERIC_COLUMNS]
        .describe()
        .round(3)
    )

    report.append(numerical_summary.to_string())

    numerical_summary.to_csv(
        RESULTS_DIR / "numerical_summary.csv"
    )

    report.append("")

    # --------------------------------------------------
    # 7. CROP DISTRIBUTION
    # --------------------------------------------------

    crop_counts = (
        df["label"]
        .value_counts()
        .sort_index()
        .rename_axis("crop")
        .reset_index(name="records")
    )

    crop_counts.to_csv(
        RESULTS_DIR / "crop_label_counts.csv",
        index=False
    )

    report.append("CROP DISTRIBUTION")
    report.append("-" * 60)

    report.append(crop_counts.to_string(index=False))

    report.append("")

    # --------------------------------------------------
    # 8. FERTILIZER DISTRIBUTION
    # --------------------------------------------------

    fertilizer_counts = (
        df["fertilizer"]
        .value_counts()
        .rename_axis("fertilizer")
        .reset_index(name="records")
    )

    fertilizer_counts.to_csv(
        RESULTS_DIR / "fertilizer_label_counts.csv",
        index=False
    )

    report.append("FERTILIZER DISTRIBUTION")
    report.append("-" * 60)

    report.append(
        fertilizer_counts.to_string(index=False)
    )

    report.append("")

    # --------------------------------------------------
    # 9. NPK STATUS AND FERTILIZER RELATIONSHIP
    # --------------------------------------------------

    status_columns = [
        "N_status",
        "P_status",
        "K_status"
    ]

    mapping = (
        df.groupby(status_columns, dropna=False)["fertilizer"]
        .agg(
            distinct_fertilizer_labels="nunique",
            fertilizer_labels=lambda s:
                " | ".join(
                    sorted(s.dropna().astype(str).unique())
                ),
            records="size"
        )
        .reset_index()
    )

    mapping.to_csv(
        RESULTS_DIR / "fertilizer_status_mapping_audit.csv",
        index=False
    )

    one_to_one = (
        mapping["distinct_fertilizer_labels"] == 1
    ).sum()

    multiple_labels = (
        mapping["distinct_fertilizer_labels"] > 1
    ).sum()

    report.append("FERTILIZER AND NPK STATUS ANALYSIS")
    report.append("-" * 60)

    report.append(
        f"Observed status combinations: {len(mapping)}"
    )

    report.append(
        f"Combinations mapped to one fertilizer: {one_to_one}"
    )

    report.append(
        f"Combinations mapped to multiple fertilizers: "
        f"{multiple_labels}"
    )

    report.append(
        "Note: This describes patterns in this CSV. "
        "It does not establish how fertilizer labels were "
        "generated or whether they are agronomically valid."
    )

    report.append("")

    # --------------------------------------------------
    # 10. BASIC VALUE CHECKS
    # --------------------------------------------------

    checks = {
        "Negative nitrogen values": (df["N"] < 0).sum(),
        "Negative phosphorus values": (df["P"] < 0).sum(),
        "Negative potassium values": (df["K"] < 0).sum(),
        "pH below 0": (df["ph"] < 0).sum(),
        "pH above 14": (df["ph"] > 14).sum(),
        "Humidity below 0": (df["humidity"] < 0).sum(),
        "Humidity above 100": (df["humidity"] > 100).sum()
    }

    report.append("BASIC VALUE VALIDATION")
    report.append("-" * 60)

    for name, count in checks.items():
        report.append(f"{name}: {count}")

    report.append(
        "Note: These are basic range checks, not complete "
        "agricultural validation."
    )

    # --------------------------------------------------
    # 11. SAVE REPORT
    # --------------------------------------------------

    report_text = "\n".join(report)

    report_path = (
        RESULTS_DIR / "dataset_analysis_report.txt"
    )

    report_path.write_text(
        report_text,
        encoding="utf-8"
    )

    print(report_text)

    print("\n--------------------------------")
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("--------------------------------")

    print("\nFiles generated:")

    print(report_path)
    print(RESULTS_DIR / "numerical_summary.csv")
    print(RESULTS_DIR / "crop_label_counts.csv")
    print(RESULTS_DIR / "fertilizer_label_counts.csv")
    print(RESULTS_DIR / "fertilizer_status_mapping_audit.csv")


# --------------------------------------------------
# 12. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
