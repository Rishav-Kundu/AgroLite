
from pathlib import Path
import pandas as pd
import json


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "datasets/splits/crop/train.csv"
VALIDATION_FILE = ROOT / "datasets/splits/crop/validation.csv"

OUTPUT_DIR = ROOT / "datasets/processed"

TRAIN_OUTPUT = OUTPUT_DIR / "crop_train_sft.jsonl"
VALIDATION_OUTPUT = OUTPUT_DIR / "crop_validation_sft.jsonl"
MANIFEST_OUTPUT = OUTPUT_DIR / "crop_sft_manifest.txt"

FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]


# ==================================================
# 2. SYSTEM INSTRUCTION
# ==================================================

SYSTEM_PROMPT = """
You are an agricultural dataset prediction assistant.

Your task is to predict the crop label represented by
a structured agricultural dataset record.

You will receive:
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

Rules:

1. Return the crop label associated with the input.
2. Return only a JSON object.
3. Use the specified crop label exactly.
4. Do not invent additional measurements.
5. Do not invent probabilities or confidence percentages.
6. The units of N, P and K are unspecified.
7. The rainfall measurement period is unspecified.

This task learns the dataset's reference labels.
It is not a verified real-world farming prescription.

Required response format:
{"crop": "crop_name"}
"""


# ==================================================
# 3. CONVERT ONE RECORD INTO A CONVERSATION
# ==================================================

def create_training_example(row):

    input_text = "\n".join(
        f"{feature}: {row[feature]}"
        for feature in FEATURES
    )

    user_message = f"""
Predict the crop label for this agricultural dataset record.

{input_text}

Return the crop label in the required JSON format.
"""

    crop_label = str(row["label"]).strip().lower()

    assistant_message = json.dumps(
        {"crop": crop_label},
        ensure_ascii=False
    )

    return {
        "source_row_id": int(row["source_row_id"]),

        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT.strip()
            },
            {
                "role": "user",
                "content": user_message.strip()
            },
            {
                "role": "assistant",
                "content": assistant_message
            }
        ]
    }


# ==================================================
# 4. CONVERT DATASET INTO JSONL
# ==================================================

def convert_dataset(input_file, output_file):

    if not input_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_file}"
        )

    df = pd.read_csv(input_file)

    required_columns = (
        ["source_row_id"] + FEATURES + ["label"]
    )

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source row IDs detected.")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found in required fields.")

    examples = []

    for _, row in df.iterrows():

        example = create_training_example(row)

        examples.append(example)

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        for example in examples:

            file.write(
                json.dumps(
                    example,
                    ensure_ascii=False
                ) + "\n"
            )

    return df, examples


# ==================================================
# 5. MAIN FUNCTION
# ==================================================

def main():

    print("\nPREPARING AGRICULTURAL SFT DATA")
    print("=" * 55)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Convert training records
    train_df, train_examples = convert_dataset(
        TRAIN_FILE,
        TRAIN_OUTPUT
    )

    # Convert validation records separately
    validation_df, validation_examples = convert_dataset(
        VALIDATION_FILE,
        VALIDATION_OUTPUT
    )

    # Check there is no source-row overlap
    train_ids = set(train_df["source_row_id"])
    validation_ids = set(validation_df["source_row_id"])

    if train_ids & validation_ids:
        raise ValueError(
            "Training and validation records overlap!"
        )

    # Check label categories
    train_labels = set(
        train_df["label"].str.lower()
    )

    validation_labels = set(
        validation_df["label"].str.lower()
    )

    if train_labels != validation_labels:
        raise ValueError(
            "Training and validation crop categories differ!"
        )

    # Save manifest
    manifest = [
        "AGRICULTURE GEN AI SFT DATA MANIFEST",
        "=" * 55,
        "",
        "Training examples:",
        str(len(train_examples)),
        "",
        "Validation examples:",
        str(len(validation_examples)),
        "",
        "Crop categories:",
        str(len(train_labels)),
        "",
        "Training-validation overlap:",
        "None",
        "",
        "Training output:",
        str(TRAIN_OUTPUT),
        "",
        "Validation output:",
        str(VALIDATION_OUTPUT),
        "",
        "Format: Conversational JSONL",
        "Task: Dataset crop-label prediction",
        "Target: Crop label",
        "",
        "IMPORTANT:",
        "These records represent dataset labels, not independently",
        "verified agricultural recommendations.",
        "The independent test dataset was not converted."
    ]

    MANIFEST_OUTPUT.write_text(
        "\n".join(manifest),
        encoding="utf-8"
    )

    # Display sample
    print("\nTRAINING EXAMPLE")
    print("-" * 55)

    print(
        json.dumps(
            train_examples[0],
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nDATA PREPARATION SUMMARY")
    print("-" * 55)

    print("Training examples:", len(train_examples))
    print("Validation examples:", len(validation_examples))
    print("Crop categories:", len(train_labels))
    print("Overlapping source records: 0")

    print("\nFiles generated:")

    print(TRAIN_OUTPUT)
    print(VALIDATION_OUTPUT)
    print(MANIFEST_OUTPUT)

    print("\nSFT DATA PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()
