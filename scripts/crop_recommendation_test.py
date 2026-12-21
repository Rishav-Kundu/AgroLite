
from pathlib import Path
import json
import time
import requests
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT / "datasets" / "splits"
    / "crop" / "train.csv"
)

VALIDATION_FILE = (
    PROJECT_ROOT / "datasets" / "splits"
    / "crop" / "validation.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results"

OUTPUT_FILE = RESULTS_DIR / "crop_e1_pilot_10_qwen3_4b.csv"

SUMMARY_FILE = RESULTS_DIR / "crop_e1_pilot_10_summary.txt"

OLLAMA_URL = "http://127.0.0.1:11434"

MODEL_NAME = "qwen3:4b"

SAMPLE_SIZE = 10

RANDOM_STATE = 42

PROMPT_VERSION = "E1-PROMPT-001"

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
# 2. OLLAMA CONNECTION
# ==================================================

def check_ollama():

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=10
        )

        response.raise_for_status()

        models = [
            item["name"]
            for item in response.json().get("models", [])
        ]

        if MODEL_NAME not in models:
            raise RuntimeError(
                f"{MODEL_NAME} not found. Available: {models}"
            )

        print(f"Ollama connected. Model: {MODEL_NAME}")

    except requests.RequestException as error:
        raise RuntimeError(
            f"Cannot connect to Ollama: {error}"
        ) from error


# ==================================================
# 3. CREATE STRUCTURED OUTPUT SCHEMA
# ==================================================

def create_schema(allowed_crops):

    return {
        "type": "object",
        "properties": {
            "recommendations": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "crop": {
                            "type": "string",
                            "enum": allowed_crops
                        },
                        "reason": {
                            "type": "string"
                        }
                    },
                    "required": ["crop", "reason"],
                    "additionalProperties": False
                }
            },
            "limitations": {
                "type": "string"
            }
        },
        "required": ["recommendations", "limitations"],
        "additionalProperties": False
    }


# ==================================================
# 4. GENERATE CROP RECOMMENDATION
# ==================================================

def get_recommendation(row, allowed_crops, schema):

    feature_text = "\n".join(
        f"{feature}: {row[feature]}"
        for feature in FEATURES
    )

    system_prompt = """
You are an agricultural crop recommendation assistant
participating in a controlled research benchmark.

Your task is to rank the three most suitable crops
based on the supplied soil and environmental features.

Rules:

1. Select exactly three different crops.
2. Rank them from most suitable to least suitable.
3. Only select crops from the supplied candidate list.
4. Give a short reason for each recommendation.
5. Do not invent numerical probabilities or percentages.
6. Do not invent nutrient thresholds.
7. The measurement units for N, P and K are not supplied.
8. The rainfall measurement period is not supplied.
9. Do not assume missing units or measurement periods.
10. Identify important limitations in your response.

These are benchmark predictions, not verified
real-world agricultural prescriptions.

Return only the JSON structure specified.
"""

    user_prompt = f"""
Recommend three crops for the following inputs:

{feature_text}

Candidate crop labels:
{", ".join(allowed_crops)}

Return three distinct crop labels in ranked order.
Provide a short reason for each and mention limitations.
Follow the supplied JSON schema exactly.
"""

    payload = {
        "model": MODEL_NAME,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        "think": False,

        "format": schema,

        "stream": False,

        "options": {
            "temperature": 0,
            "seed": RANDOM_STATE,
            "num_predict": 450
        }
    }

    start_time = time.perf_counter()

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json=payload,
        timeout=300
    )

    latency = time.perf_counter() - start_time

    response.raise_for_status()

    result = response.json()

    content = result.get("message", {}).get("content", "")

    if not content.strip():
        raise ValueError("Model returned empty content.")

    parsed = json.loads(content)

    recommendations = parsed.get("recommendations", [])

    if len(recommendations) != 3:
        raise ValueError(
            "Model did not return exactly three recommendations."
        )

    predictions = []

    reasons = []

    for item in recommendations:

        crop = str(item["crop"]).strip().lower()

        if crop not in allowed_crops:
            raise ValueError(
                f"Invalid crop returned: {crop}"
            )

        if crop in predictions:
            raise ValueError(
                f"Duplicate crop returned: {crop}"
            )

        predictions.append(crop)

        reasons.append(
            str(item.get("reason", ""))
        )

    if len(set(predictions)) != 3:
        raise ValueError("Recommendations are not unique.")

    return {
        "predictions": predictions,
        "reasons": reasons,
        "limitations": parsed.get("limitations", ""),
        "raw_response": content,
        "latency": round(latency, 3),
        "prompt_tokens": result.get("prompt_eval_count"),
        "completion_tokens": result.get("eval_count"),
        "completion_reason": result.get("done_reason"),
        "thinking_field_present": bool(
            result.get("message", {}).get("thinking", "")
        )
    }


# ==================================================
# 5. MAIN EXPERIMENT
# ==================================================

def main():

    print("\n" + "=" * 55)
    print("E1 - AUTOMATED CROP RECOMMENDATION EXPERIMENT")
    print("=" * 55)

    # Check input files
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Read datasets
    train_df = pd.read_csv(TRAIN_FILE)

    validation_df = pd.read_csv(VALIDATION_FILE)

    # Derive allowed crop names from training data only
    allowed_crops = sorted(
        train_df["label"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
        .unique()
        .tolist()
    )

    # Validate validation dataset columns
    required_columns = FEATURES + ["label"]

    missing = [
        column for column in required_columns
        if column not in validation_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing validation columns: {missing}"
        )

    # Select a reproducible random sample of 10 records
    sample_df = validation_df.sample(
        n=min(SAMPLE_SIZE, len(validation_df)),
        random_state=RANDOM_STATE
    )

    # Keep all original selected records
    sample_df = sample_df.reset_index(drop=True)

    schema = create_schema(allowed_crops)

    check_ollama()

    print(f"Available crop categories: {len(allowed_crops)}")
    print(f"Selected validation records: {len(sample_df)}")

    print("\nStarting experiment...\n")

    results = []

    # ==============================================
    # PROCESS EACH RECORD
    # ==============================================

    for index, row in sample_df.iterrows():

        case_number = index + 1

        reference = str(row["label"]).strip().lower()

        source_id = row.get(
            "source_row_id",
            index + 1
        )

        print("-" * 55)
        print(f"CASE {case_number}/{len(sample_df)}")
        print(f"Reference crop: {reference}")

        record = {
            "experiment": "E1",
            "prompt_version": PROMPT_VERSION,
            "model": MODEL_NAME,
            "source_row_id": source_id,
            "reference_crop": reference
        }

        for feature in FEATURES:
            record[feature] = row[feature]

        try:

            output = get_recommendation(
                row,
                allowed_crops,
                schema
            )

            predictions = output["predictions"]

            top1 = predictions[0]

            top3_correct = reference in predictions

            top1_correct = top1 == reference

            record.update({

                "predicted_top1": predictions[0],

                "predicted_top2": predictions[1],

                "predicted_top3": predictions[2],

                "top1_correct": top1_correct,

                "top3_correct": top3_correct,

                "reason_top1": output["reasons"][0],

                "reason_top2": output["reasons"][1],

                "reason_top3": output["reasons"][2],

                "limitations": output["limitations"],

                "latency_seconds": output["latency"],

                "prompt_tokens": output["prompt_tokens"],

                "completion_tokens": output["completion_tokens"],

                "completion_reason": output["completion_reason"],

                "thinking_field_present": output["thinking_field_present"],

                "raw_response": output["raw_response"],

                "error": ""

            })

            print("Predicted top 3:", predictions)

            print("Top 1 correct:", top1_correct)

            print("Top 3 correct:", top3_correct)

            print("Response time:", output["latency"], "seconds")

        except Exception as error:

            record.update({

                "predicted_top1": "",

                "predicted_top2": "",

                "predicted_top3": "",

                "top1_correct": None,

                "top3_correct": None,

                "reason_top1": "",

                "reason_top2": "",

                "reason_top3": "",

                "limitations": "",

                "latency_seconds": None,

                "prompt_tokens": None,

                "completion_tokens": None,

                "completion_reason": "",

                "thinking_field_present": False,

                "raw_response": "",

                "error": str(error)

            })

            print("ERROR:", error)

        results.append(record)

    # ==============================================
    # SAVE EXPERIMENT RESULTS
    # ==============================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ==============================================
    # CALCULATE PILOT METRICS
    # ==============================================

    valid_results = results_df[
        results_df["error"] == ""
    ].copy()

    total_cases = len(results_df)

    valid_cases = len(valid_results)

    summary_lines = [
        "E1 - CROP RECOMMENDATION PILOT REPORT",
        "=" * 55,
        f"Model: {MODEL_NAME}",
        f"Prompt version: {PROMPT_VERSION}",
        f"Sample size: {total_cases}",
        f"Valid predictions: {valid_cases}",
        f"Failed predictions: {total_cases - valid_cases}",
        ""
    ]

    if valid_cases > 0:

        top1_accuracy = valid_results[
            "top1_correct"
        ].astype(bool).mean()

        top3_accuracy = valid_results[
            "top3_correct"
        ].astype(bool).mean()

        average_latency = valid_results[
            "latency_seconds"
        ].mean()

        summary_lines.extend([
            f"Top-1 accuracy: {top1_accuracy:.2%}",
            f"Top-3 accuracy: {top3_accuracy:.2%}",
            f"Average response time: {average_latency:.3f} seconds"
        ])

    else:

        summary_lines.append(
            "No valid predictions. Metrics could not be calculated."
        )

    summary_lines.extend([
        "",
        "NOTE:",
        "This is a 10-record pilot, not a final benchmark.",
        "The reference labels are dataset labels, not independently",
        "verified agronomic ground truth.",
        "The test dataset has not been used.",
        "",
        f"Results CSV: {OUTPUT_FILE}"
    ])

    summary_text = "\n".join(summary_lines)

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print(summary_text)
    print("=" * 55)

    print("\nExperiment completed.")

    print("Results saved to:", OUTPUT_FILE)

    print("Summary saved to:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
