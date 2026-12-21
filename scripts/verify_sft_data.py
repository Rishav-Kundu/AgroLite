
from pathlib import Path
import pandas as pd
import json

from transformers import AutoTokenizer


# ==============================================
# 1. CONFIGURATION
# ==============================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_CSV = ROOT / "datasets/splits/crop/train.csv"
VAL_CSV = ROOT / "datasets/splits/crop/validation.csv"

TRAIN_JSONL = ROOT / "datasets/processed/crop_train_sft.jsonl"
VAL_JSONL = ROOT / "datasets/processed/crop_validation_sft.jsonl"

MODEL_ID = "Qwen/Qwen3-4B-Base"

REPORT_FILE = ROOT / "results/sft_verification_report.txt"


# ==============================================
# 2. LOAD JSONL FILE
# ==============================================

def load_jsonl(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    examples = []

    with file_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            try:
                examples.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return examples


# ==============================================
# 3. VERIFY TRAINING AND VALIDATION EXAMPLES
# ==============================================

def verify_examples(examples, original_df, name):

    errors = []

    original = original_df.set_index(
        "source_row_id",
        verify_integrity=True
    )

    ids = []

    for index, example in enumerate(examples, start=1):

        source_id = example.get("source_row_id")

        ids.append(source_id)

        if source_id not in original.index:

            errors.append(
                f"{name}: Unknown source row ID {source_id}"
            )

            continue

        messages = example.get("messages", [])

        if len(messages) != 3:

            errors.append(
                f"{name}: Incorrect message count at example {index}"
            )

            continue

        roles = [
            message.get("role")
            for message in messages
        ]

        if roles != ["system", "user", "assistant"]:

            errors.append(
                f"{name}: Invalid message roles at example {index}"
            )

            continue

        try:

            # Extract assistant's expected crop label
            target = json.loads(
                messages[2]["content"]
            )

            predicted_label = str(
                target.get("crop", "")
            ).strip().lower()

            # Obtain actual label from original CSV
            actual_label = str(
                original.loc[source_id, "label"]
            ).strip().lower()

            if predicted_label != actual_label:

                errors.append(
                    f"{name}: Label mismatch for source ID {source_id}"
                )

        except (ValueError, TypeError, AttributeError, KeyError):

            errors.append(
                f"{name}: Invalid assistant JSON at example {index}"
            )

    # Check duplicate source IDs
    if len(ids) != len(set(ids)):

        errors.append(
            f"{name}: Duplicate source IDs found"
        )

    # Check whether all original records are represented
    if set(ids) != set(original_df["source_row_id"]):

        errors.append(
            f"{name}: JSONL source IDs do not match original split"
        )

    return errors


# ==============================================
# 4. COUNT ACTUAL TOKENS
# ==============================================

def count_tokens(tokenizer, messages):

    tokenized = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True
    )

    input_ids = tokenized["input_ids"]

    # Handle tensor output
    if hasattr(input_ids, "shape"):

        token_count = int(input_ids.shape[-1])

    # Handle nested list output
    elif (
        len(input_ids) > 0
        and isinstance(input_ids[0], (list, tuple))
    ):

        token_count = len(input_ids[0])

    # Handle normal list output
    else:

        token_count = len(input_ids)

    return token_count


# ==============================================
# 5. MAIN FUNCTION
# ==============================================

def main():

    print("\nAGRICULTURAL SFT DATA VERIFICATION")
    print("=" * 50)

    # Check original CSV files
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(TRAIN_CSV)

    if not VAL_CSV.exists():
        raise FileNotFoundError(VAL_CSV)

    # Load original datasets
    train_df = pd.read_csv(TRAIN_CSV)

    val_df = pd.read_csv(VAL_CSV)

    # Load JSONL datasets
    train_examples = load_jsonl(TRAIN_JSONL)

    val_examples = load_jsonl(VAL_JSONL)

    errors = []

    # ==========================================
    # 5A. VERIFY TRAINING DATA
    # ==========================================

    print("\nVerifying training examples...")

    errors.extend(
        verify_examples(
            train_examples,
            train_df,
            "TRAIN"
        )
    )

    print("Training verification completed.")

    # ==========================================
    # 5B. VERIFY VALIDATION DATA
    # ==========================================

    print("\nVerifying validation examples...")

    errors.extend(
        verify_examples(
            val_examples,
            val_df,
            "VALIDATION"
        )
    )

    print("Validation verification completed.")

    # ==========================================
    # 5C. CHECK DATA OVERLAP
    # ==========================================

    train_ids = set(
        train_df["source_row_id"]
    )

    val_ids = set(
        val_df["source_row_id"]
    )

    overlap = train_ids & val_ids

    if overlap:

        errors.append(
            "Training/validation overlap detected"
        )

    # ==========================================
    # 6. VERIFY QWEN TOKENIZER
    # ==========================================

    print("\nLoading Qwen tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    token_count = 0

    if not tokenizer.chat_template:

        errors.append(
            "Qwen tokenizer has no chat template"
        )

    else:

        # Take first training example
        sample_messages = train_examples[0]["messages"]

        # Count actual tokens
        token_count = count_tokens(
            tokenizer,
            sample_messages
        )

        print("Qwen tokenizer loaded successfully.")

        print("Chat template available: Yes")

        print("Sample token count:", token_count)

        # A complete agricultural conversation
        # should contain substantially more than 20 tokens.
        if token_count <= 20:

            errors.append(
                f"Unexpectedly small token count: {token_count}"
            )

    # ==========================================
    # 7. GENERATE VERIFICATION REPORT
    # ==========================================

    report = [

        "AGRICULTURAL SFT VERIFICATION REPORT",

        "=" * 50,

        f"Training examples: {len(train_examples)}",

        f"Validation examples: {len(val_examples)}",

        f"Training categories: {train_df['label'].nunique()}",

        f"Validation categories: {val_df['label'].nunique()}",

        f"Training-validation overlap: {len(overlap)}",

        f"Tokenizer: {MODEL_ID}",

        f"Sample token count: {token_count}",

        "",

        "VERIFICATION ERRORS:"
    ]

    if errors:

        report.extend(errors)

        report.append(
            f"\nTotal errors: {len(errors)}"
        )

    else:

        report.append("None")

        report.append("All checks passed.")

    # Save report
    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # Display report
    print("\n" + "=" * 50)

    print("\n".join(report))

    print("\nReport saved to:")
    print(REPORT_FILE)

    if errors:

        raise RuntimeError(
            "SFT verification failed. Review the report."
        )

    print("\nSFT DATA VERIFICATION SUCCESSFUL!")


# ==============================================
# 8. PROGRAM ENTRY POINT
# ==============================================

if __name__ == "__main__":

    main()
