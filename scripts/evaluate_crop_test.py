
import os

# Keep Hugging Face cache and temporary files on D:.
os.environ.setdefault("HF_HOME", "D:/HF_CACHE")
os.environ.setdefault("HF_HUB_CACHE", "D:/HF_CACHE/hub")
os.environ.setdefault("TEMP", "D:/HF_TEMP")
os.environ.setdefault("TMP", "D:/HF_TEMP")
os.environ.setdefault("TMPDIR", "D:/HF_TEMP")
os.environ.setdefault("USE_HUB_KERNELS", "0")

import gc
import json
import re
import csv

import torch
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from peft import PeftModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_ID = "Qwen/Qwen3-4B-Base"

TRAIN_FILE = "datasets/splits/crop/train.csv"
VALIDATION_FILE = "datasets/splits/crop/validation.csv"
TEST_FILE = "datasets/splits/crop/test.csv"

SFT_FILE = "datasets/processed/crop_train_sft.jsonl"

ADAPTER_DIR = "models/crop_qlora_v1/final_adapter"

RESULTS_DIR = "results"

MAX_NEW_TOKENS = 32

EXPECTED_TEST_SIZE = 330


# ============================================================
# 2. LOAD AND VERIFY TEST DATA
# ============================================================

def load_test_data():

    print("\nLoading datasets...")

    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)
    test_df = pd.read_csv(TEST_FILE)

    if len(test_df) != EXPECTED_TEST_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SIZE} test examples, "
            f"found {len(test_df)}."
        )

    required_columns = [
        "source_row_id",
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
        "label",
    ]

    for column in required_columns:

        if column not in test_df.columns:
            raise ValueError(
                f"Missing test column: {column}"
            )

    # Check that test records do not overlap with
    # training or validation records.

    test_ids = set(
        test_df["source_row_id"].astype(str)
    )

    train_ids = set(
        train_df["source_row_id"].astype(str)
    )

    validation_ids = set(
        validation_df["source_row_id"].astype(str)
    )

    train_overlap = test_ids.intersection(train_ids)

    validation_overlap = test_ids.intersection(
        validation_ids
    )

    if train_overlap or validation_overlap:
        raise ValueError(
            "Test dataset overlaps with training or validation data."
        )

    allowed_crops = set(
        train_df["label"].astype(str).str.lower().unique()
    )

    if len(allowed_crops) != 22:
        raise ValueError(
            f"Expected 22 crop categories, found {len(allowed_crops)}."
        )

    # Reuse the exact system instruction used during SFT.

    with open(SFT_FILE, "r", encoding="utf-8") as file:

        first_record = None

        for line in file:
            if line.strip():
                first_record = json.loads(line)
                break

    if first_record is None:
        raise ValueError("SFT dataset is empty.")

    system_message = next(
        message["content"]
        for message in first_record["messages"]
        if message["role"] == "system"
    )

    print("Training examples:", len(train_df))
    print("Validation examples:", len(validation_df))
    print("Test examples:", len(test_df))
    print("Crop categories:", len(allowed_crops))
    print("Test overlap with training: 0")
    print("Test overlap with validation: 0")

    return test_df, allowed_crops, system_message


# ============================================================
# 3. CREATE USER INPUT
# ============================================================

def create_user_message(row):

    return f"""Predict the crop label for this agricultural dataset record.

N: {row['N']}
P: {row['P']}
K: {row['K']}
temperature: {row['temperature']}
humidity: {row['humidity']}
ph: {row['ph']}
rainfall: {row['rainfall']}

Return the crop label in the required JSON format."""


# ============================================================
# 4. EXTRACT PREDICTED CROP
# ============================================================

def extract_crop(raw_output, allowed_crops):

    # First, search for the required JSON field.

    match = re.search(
        r'"crop"\s*:\s*"([^"]+)"',
        raw_output,
        re.IGNORECASE,
    )

    if match:

        candidate = match.group(1).strip().lower()

        if candidate in allowed_crops:
            return candidate

        return ""

    # Also accept a response containing only a crop name.

    cleaned = raw_output.strip().lower()

    cleaned = cleaned.strip(
        " \t\r\n\"'`.,:;[]{}"
    )

    if cleaned in allowed_crops:
        return cleaned

    # Do not guess from explanations containing multiple
    # possible crop names.

    return ""


# ============================================================
# 5. GENERATE ONE PREDICTION
# ============================================================

def generate_prediction(
    model,
    tokenizer,
    system_message,
    row,
    allowed_crops,
):

    user_message = create_user_message(row)

    messages = [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    # FIX: Explicitly return a dictionary-like BatchEncoding.
    # Extract input_ids as a real PyTorch tensor.

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to("cuda")

    if "attention_mask" in encoded:

        attention_mask = encoded[
            "attention_mask"
        ].to("cuda")

    else:

        attention_mask = torch.ones_like(input_ids)

    # Generate the response without updating model weights.

    with torch.inference_mode():

        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Remove the original prompt from the generated sequence.

    new_tokens = generated[
        0, input_ids.shape[1]:
    ]

    raw_output = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    ).strip()

    predicted_crop = extract_crop(
        raw_output,
        allowed_crops,
    )

    del encoded
    del input_ids
    del attention_mask
    del generated
    del new_tokens

    return predicted_crop, raw_output


# ============================================================
# 6. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model,
    tokenizer,
    system_message,
    test_df,
    allowed_crops,
    model_name,
    output_file,
):

    print("\n" + "=" * 65)
    print("EVALUATING:", model_name)
    print("=" * 65)

    model.eval()
    model.config.use_cache = True

    correct = 0
    parseable = 0

    results = []

    total = len(test_df)

    for position, (_, row) in enumerate(
        test_df.iterrows(),
        start=1
    ):

        predicted_crop, raw_output = generate_prediction(
            model,
            tokenizer,
            system_message,
            row,
            allowed_crops,
        )

        actual_crop = str(
            row["label"]
        ).strip().lower()

        valid_prediction = (
            predicted_crop in allowed_crops
        )

        if valid_prediction:
            parseable += 1

        exact_match = (
            valid_prediction
            and predicted_crop == actual_crop
        )

        if exact_match:
            correct += 1

        results.append({

            "source_row_id": row["source_row_id"],

            "actual_crop": actual_crop,

            "predicted_crop": predicted_crop,

            "parse_success": valid_prediction,

            "exact_match": exact_match,

            "raw_output": raw_output,
        })

        if position % 25 == 0 or position == total:

            print(
                f"Evaluated {position}/{total} examples"
            )

    accuracy = correct / total * 100

    parse_rate = parseable / total * 100

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Save individual predictions.

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source_row_id",
                "actual_crop",
                "predicted_crop",
                "parse_success",
                "exact_match",
                "raw_output",
            ],
        )

        writer.writeheader()

        writer.writerows(results)

    summary = {

        "model": model_name,

        "total_examples": total,

        "correct_predictions": correct,

        "incorrect_predictions": total - correct,

        "parseable_predictions": parseable,

        "unparseable_predictions": total - parseable,

        "test_accuracy_percent": round(
            accuracy, 2
        ),

        "parse_rate_percent": round(
            parse_rate, 2
        ),

        "prediction_file": output_file,
    }

    print("\nRESULTS")

    print("Correct predictions:", correct)

    print("Incorrect predictions:", total - correct)

    print("Parseable predictions:", parseable)

    print("Unparseable predictions:", total - parseable)

    print(f"Test accuracy: {accuracy:.2f}%")

    print(f"Parse rate: {parse_rate:.2f}%")

    return summary


# ============================================================
# 7. MAIN EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("AGRICULTURE GENAI - INDEPENDENT CROP TEST")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    if not os.path.isdir(ADAPTER_DIR):
        raise FileNotFoundError(
            f"Fine-tuned adapter not found: {ADAPTER_DIR}"
        )

    print("\nGPU:", torch.cuda.get_device_name(0))

    test_df, allowed_crops, system_message = (
        load_test_data()
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    # Configure 4-bit NF4 quantization.

    quantization_config = BitsAndBytesConfig(

        load_in_4bit=True,

        bnb_4bit_quant_type="nf4",

        bnb_4bit_compute_dtype=torch.float16,

        bnb_4bit_use_double_quant=True,
    )

    # --------------------------------------------------------
    # TEST 1: ORIGINAL QWEN MODEL
    # --------------------------------------------------------

    print("\nLoading original Qwen3-4B-Base...")

    base_model = AutoModelForCausalLM.from_pretrained(

        MODEL_ID,

        quantization_config=quantization_config,

        device_map={"": 0},

        dtype=torch.float16,

        low_cpu_mem_usage=True,
    )

    base_model.eval()

    baseline_summary = evaluate_model(

        base_model,

        tokenizer,

        system_message,

        test_df,

        allowed_crops,

        "Original Qwen3-4B-Base",

        os.path.join(
            RESULTS_DIR,
            "crop_base_test_predictions.csv",
        ),
    )

    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # TEST 2: FINE-TUNED QWEN MODEL
    # --------------------------------------------------------

    print("\nLoading saved LoRA adapter...")

    fine_tuned_model = PeftModel.from_pretrained(

        base_model,

        ADAPTER_DIR,

        is_trainable=False,
    )

    fine_tuned_model.eval()

    print("Fine-tuned adapter loaded successfully.")

    finetuned_summary = evaluate_model(

        fine_tuned_model,

        tokenizer,

        system_message,

        test_df,

        allowed_crops,

        "Qwen3-4B + Fine-tuned LoRA",

        os.path.join(
            RESULTS_DIR,
            "crop_finetuned_test_predictions.csv",
        ),
    )

    # --------------------------------------------------------
    # SAVE TEST COMPARISON
    # --------------------------------------------------------

    comparison = {

        "evaluation": "Independent crop test",

        "test_examples": len(test_df),

        "test_set_used_for_training": False,

        "test_set_used_for_validation": False,

        "baseline": baseline_summary,

        "fine_tuned": finetuned_summary,

        "accuracy_improvement_percentage_points": round(

            finetuned_summary["test_accuracy_percent"]
            - baseline_summary["test_accuracy_percent"],

            2,
        ),
    }

    summary_file = os.path.join(

        RESULTS_DIR,

        "crop_independent_test_summary.json",
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INDEPENDENT TEST COMPLETED")
    print("=" * 65)

    print(

        "Original model test accuracy:",

        f"{baseline_summary['test_accuracy_percent']:.2f}%"
    )

    print(

        "Fine-tuned model test accuracy:",

        f"{finetuned_summary['test_accuracy_percent']:.2f}%"
    )

    print(

        "Accuracy improvement:",

        f"{comparison['accuracy_improvement_percentage_points']:.2f}",

        "percentage points",
    )

    print("\nSaved results:")

    print(
        "Original predictions:",
        "results/crop_base_test_predictions.csv"
    )

    print(
        "Fine-tuned predictions:",
        "results/crop_finetuned_test_predictions.csv"
    )

    print(
        "Final summary:",
        summary_file
    )

    # Release GPU memory.

    del fine_tuned_model
    del base_model
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    print("\nGPU memory released.")
    print("TEST FINISHED.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except torch.cuda.OutOfMemoryError:

        print("\nGPU OUT OF MEMORY.")

        print(
            "The evaluation exceeded available GPU memory. "
            "The saved adapter and test dataset have not been modified."
        )

        raise
