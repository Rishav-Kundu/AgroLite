
import os

# Disable optional Hub kernels. Use standard PyTorch operations.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import gc
import csv
import json
import math
import random
import re
import time

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

MODEL_ID = "Qwen/Qwen3-4B-Base"

TRAIN_FILE = "datasets/processed/crop_train_sft.jsonl"
VALIDATION_FILE = "datasets/processed/crop_validation_sft.jsonl"

OUTPUT_DIR = "models/crop_qlora_v1"
RESULTS_DIR = "results"

FINAL_ADAPTER_DIR = os.path.join(
    OUTPUT_DIR, "final_adapter"
)

MAX_LENGTH = 384

EPOCHS = 1
LEARNING_RATE = 1e-4

GRADIENT_ACCUMULATION = 4
MAX_GRAD_NORM = 1.0

LORA_RANK = 4
LORA_ALPHA = 8

SEED = 42
CHECKPOINT_INTERVAL = 100

MAX_GENERATION_TOKENS = 32


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. LOAD AND TOKENIZE SFT DATA
# ============================================================

def load_sft_dataset(tokenizer, file_path, dataset_name):

    print(f"\nLoading {dataset_name} dataset...")

    examples = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)
            messages = record["messages"]

            if len(messages) < 2:
                raise ValueError(
                    f"Invalid conversation at line {line_number}"
                )

            prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
            )

            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            prompt_ids = tokenizer(
                prompt_text,
                add_special_tokens=False,
            )["input_ids"]

            full_ids = tokenizer(
                full_text,
                add_special_tokens=False,
            )["input_ids"]

            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    f"Prompt mismatch at line {line_number}"
                )

            if len(full_ids) > MAX_LENGTH:
                raise ValueError(
                    f"Example at line {line_number} exceeds "
                    f"{MAX_LENGTH} tokens."
                )

            target_ids = full_ids[len(prompt_ids):]

            if len(target_ids) == 0:
                raise ValueError(
                    f"Empty assistant answer at line {line_number}"
                )

            assistant_content = messages[-1]["content"]

            try:
                expected_crop = json.loads(
                    assistant_content
                )["crop"]
            except (json.JSONDecodeError, KeyError, TypeError):
                raise ValueError(
                    f"Could not read crop label at line {line_number}"
                )

            # -100 tells PyTorch not to calculate loss on
            # the system and user prompt tokens.
            labels = (
                [-100] * len(prompt_ids) + target_ids
            )

            examples.append({
                "input_ids": full_ids,
                "labels": labels,
                "prompt_ids": prompt_ids,
                "expected_crop": str(expected_crop).lower(),
                "source_row_id": record.get("source_row_id", ""),
                "target_length": len(target_ids),
            })

    if not examples:
        raise ValueError(
            f"No examples found in {file_path}"
        )

    print(f"{dataset_name} examples loaded: {len(examples)}")

    return examples


# ============================================================
# 4. EXTRACT PREDICTED CROP FROM MODEL OUTPUT
# ============================================================

def extract_crop(model_output):

    # Look for the expected JSON field even if the model
    # generates a little extra text around it.

    match = re.search(
        r'"crop"\s*:\s*"([^"]+)"',
        model_output,
        re.IGNORECASE,
    )

    if match:
        return match.group(1).strip().lower()

    try:
        parsed = json.loads(model_output)
        return str(parsed.get("crop", "")).strip().lower()
    except (json.JSONDecodeError, AttributeError):
        return ""


# ============================================================
# 5. GENERATIVE VALIDATION ACCURACY
# ============================================================

def evaluate_predictions(
    model,
    tokenizer,
    examples,
    output_file,
    stage_name,
):

    print("\n" + "=" * 60)
    print(f"{stage_name} - VALIDATION PREDICTIONS")
    print("=" * 60)

    model.eval()
    model.config.use_cache = True

    correct = 0
    rows = []

    for index, example in enumerate(examples, start=1):

        prompt_ids = example["prompt_ids"]

        input_tensor = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device="cuda",
        )

        attention_mask = torch.ones_like(input_tensor)

        with torch.inference_mode():

            generated = model.generate(
                input_ids=input_tensor,
                attention_mask=attention_mask,
                max_new_tokens=MAX_GENERATION_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        new_tokens = generated[0, len(prompt_ids):]

        raw_output = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        predicted_crop = extract_crop(raw_output)

        expected_crop = example["expected_crop"]

        exact_match = (
            predicted_crop == expected_crop
        )

        if exact_match:
            correct += 1

        rows.append({
            "source_row_id": example["source_row_id"],
            "expected_crop": expected_crop,
            "predicted_crop": predicted_crop,
            "exact_match": exact_match,
            "raw_output": raw_output,
        })

        if index % 50 == 0 or index == len(examples):
            print(
                f"Evaluated {index}/{len(examples)} examples"
            )

        del input_tensor, attention_mask, generated

    os.makedirs(RESULTS_DIR, exist_ok=True)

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
                "expected_crop",
                "predicted_crop",
                "exact_match",
                "raw_output",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    accuracy = correct / len(examples)

    print("\nCorrect predictions:", correct)
    print("Total examples:", len(examples))
    print(f"Exact-match accuracy: {accuracy * 100:.2f}%")

    return {
        "correct": correct,
        "total": len(examples),
        "accuracy": accuracy,
        "prediction_file": output_file,
    }


# ============================================================
# 6. MAIN TRAINING PROCESS
# ============================================================

def main():

    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 65)
    print("AGRICULTURE GENAI - CROP QLORA FINE-TUNING")
    print("=" * 65)

    print("\nGPU:", torch.cuda.get_device_name(0))

    free_memory, total_memory = torch.cuda.mem_get_info(0)

    print(
        f"Free VRAM: {free_memory / 1024**3:.2f} GB"
    )

    print(
        f"Total VRAM: {total_memory / 1024**3:.2f} GB"
    )

    # --------------------------------------------------------
    # PHASE A: TOKENIZER
    # --------------------------------------------------------

    print("\nPHASE A: LOADING TOKENIZER")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("Tokenizer loaded.")

    # --------------------------------------------------------
    # PHASE B: DATASETS
    # --------------------------------------------------------

    train_examples = load_sft_dataset(
        tokenizer,
        TRAIN_FILE,
        "TRAINING",
    )

    validation_examples = load_sft_dataset(
        tokenizer,
        VALIDATION_FILE,
        "VALIDATION",
    )

    print("\nDataset preparation completed.")

    # --------------------------------------------------------
    # PHASE C: QUANTIZED BASE MODEL
    # --------------------------------------------------------

    print("\nPHASE C: LOADING 4-BIT BASE MODEL")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    print("Base model loaded.")

    # --------------------------------------------------------
    # PHASE D: BASELINE EVALUATION
    # --------------------------------------------------------

    print("\nPHASE D: BASELINE EVALUATION")
    print("Evaluating the original model before fine-tuning.")

    baseline_results = evaluate_predictions(
        model,
        tokenizer,
        validation_examples,
        os.path.join(
            RESULTS_DIR,
            "crop_baseline_validation_predictions.csv",
        ),
        "BASELINE",
    )

    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # PHASE E: QLORA PREPARATION
    # --------------------------------------------------------

    print("\nPHASE E: PREPARING QLORA")

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
    )

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError("No trainable parameters found.")

    # --------------------------------------------------------
    # PHASE F: OPTIMIZER AND SCHEDULER
    # --------------------------------------------------------

    print("\nPHASE F: CONFIGURING TRAINING")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=0.0,
    )

    total_optimizer_steps = math.ceil(
        len(train_examples) / GRADIENT_ACCUMULATION
    ) * EPOCHS

    warmup_steps = max(
        1,
        int(total_optimizer_steps * 0.05),
    )

    def learning_rate_schedule(current_step):

        if current_step < warmup_steps:
            return (current_step + 1) / warmup_steps

        remaining = total_optimizer_steps - current_step

        decay_steps = max(
            1,
            total_optimizer_steps - warmup_steps,
        )

        return max(0.0, remaining / decay_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_schedule,
    )

    print("Training examples:", len(train_examples))
    print("Epochs:", EPOCHS)
    print("Gradient accumulation:", GRADIENT_ACCUMULATION)
    print("Optimizer steps:", total_optimizer_steps)
    print("Learning rate:", LEARNING_RATE)
    print("Maximum sequence length:", MAX_LENGTH)

    # --------------------------------------------------------
    # PHASE G: ACTUAL FINE-TUNING
    # --------------------------------------------------------

    print("\nPHASE G: STARTING FINE-TUNING")

    model.train()
    model.config.use_cache = False

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    training_start = time.perf_counter()

    optimizer_step = 0
    epoch_losses = []

    log_file_path = os.path.join(
        RESULTS_DIR,
        "crop_qlora_training_log.csv",
    )

    with open(
        log_file_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as log_file:

        log_writer = csv.DictWriter(
            log_file,
            fieldnames=[
                "epoch",
                "optimizer_step",
                "average_loss",
                "learning_rate",
                "gradient_norm",
            ],
        )

        log_writer.writeheader()

        for epoch in range(EPOCHS):

            print(f"\nStarting epoch {epoch + 1}/{EPOCHS}")

            shuffled_indices = list(
                range(len(train_examples))
            )

            random.shuffle(shuffled_indices)

            epoch_total_loss = 0.0
            epoch_example_count = 0

            for group_start in range(
                0,
                len(shuffled_indices),
                GRADIENT_ACCUMULATION,
            ):

                group_indices = shuffled_indices[
                    group_start:
                    group_start + GRADIENT_ACCUMULATION
                ]

                group_size = len(group_indices)

                optimizer.zero_grad(set_to_none=True)

                group_loss_values = []

                for example_index in group_indices:

                    example = train_examples[example_index]

                    input_ids = torch.tensor(
                        [example["input_ids"]],
                        dtype=torch.long,
                        device="cuda",
                    )

                    labels = torch.tensor(
                        [example["labels"]],
                        dtype=torch.long,
                        device="cuda",
                    )

                    attention_mask = torch.ones_like(input_ids)

                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )

                    loss = outputs.loss

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            "Non-finite training loss detected."
                        )

                    group_loss_values.append(loss.item())

                    # Scale loss for gradient accumulation.
                    (loss / group_size).backward()

                    del outputs, loss
                    del input_ids, labels, attention_mask

                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    MAX_GRAD_NORM,
                )

                optimizer.step()
                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                optimizer_step += 1

                average_group_loss = (
                    sum(group_loss_values) / group_size
                )

                epoch_total_loss += sum(group_loss_values)
                epoch_example_count += group_size

                epoch_losses.append(average_group_loss)

                if (
                    optimizer_step % 25 == 0
                    or optimizer_step == total_optimizer_steps
                ):

                    current_lr = scheduler.get_last_lr()[0]

                    log_writer.writerow({
                        "epoch": epoch + 1,
                        "optimizer_step": optimizer_step,
                        "average_loss": average_group_loss,
                        "learning_rate": current_lr,
                        "gradient_norm": float(gradient_norm),
                    })

                    log_file.flush()

                    print(
                        f"Step {optimizer_step}/{total_optimizer_steps} | "
                        f"Loss: {average_group_loss:.4f} | "
                        f"LR: {current_lr:.7f} | "
                        f"Grad norm: {float(gradient_norm):.4f}"
                    )

                # Periodic adapter checkpoints protect progress.
                if (
                    optimizer_step % CHECKPOINT_INTERVAL == 0
                ):

                    checkpoint_path = os.path.join(
                        OUTPUT_DIR,
                        f"checkpoint-step-{optimizer_step}",
                    )

                    model.save_pretrained(checkpoint_path)

                    print(
                        "Checkpoint saved:",
                        checkpoint_path,
                    )

            epoch_average_loss = (
                epoch_total_loss / epoch_example_count
            )

            print(
                f"\nEpoch {epoch + 1} average training loss: "
                f"{epoch_average_loss:.4f}"
            )

    training_seconds = (
        time.perf_counter() - training_start
    )

    # --------------------------------------------------------
    # PHASE H: SAVE FINAL ADAPTER
    # --------------------------------------------------------

    print("\nPHASE H: SAVING FINAL ADAPTER")

    os.makedirs(FINAL_ADAPTER_DIR, exist_ok=True)

    model.save_pretrained(FINAL_ADAPTER_DIR)
    tokenizer.save_pretrained(FINAL_ADAPTER_DIR)

    print("Final adapter saved:", FINAL_ADAPTER_DIR)

    peak_gpu_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print(
        f"Peak training GPU allocation: {peak_gpu_memory:.2f} GB"
    )

    # --------------------------------------------------------
    # PHASE I: POST-TRAINING EVALUATION
    # --------------------------------------------------------

    print("\nPHASE I: POST-TRAINING VALIDATION")

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    model.config.use_cache = True

    post_training_results = evaluate_predictions(
        model,
        tokenizer,
        validation_examples,
        os.path.join(
            RESULTS_DIR,
            "crop_qlora_validation_predictions.csv",
        ),
        "FINE-TUNED MODEL",
    )

    # --------------------------------------------------------
    # PHASE J: SAVE EXPERIMENT SUMMARY
    # --------------------------------------------------------

    summary = {
        "experiment": "Crop recommendation QLoRA",
        "base_model": MODEL_ID,
        "training_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "test_examples_used": 0,
        "epochs": EPOCHS,
        "sequence_limit": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "baseline_validation_accuracy": (
            baseline_results["accuracy"]
        ),
        "fine_tuned_validation_accuracy": (
            post_training_results["accuracy"]
        ),
        "baseline_correct": baseline_results["correct"],
        "fine_tuned_correct": post_training_results["correct"],
        "peak_training_gpu_memory_gb": peak_gpu_memory,
        "training_time_seconds": training_seconds,
        "final_adapter": FINAL_ADAPTER_DIR,
    }

    summary_path = os.path.join(
        RESULTS_DIR,
        "crop_qlora_experiment_summary.json",
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("CROP QLORA FINE-TUNING COMPLETED")
    print("=" * 65)

    print(
        f"Baseline validation accuracy: "
        f"{baseline_results['accuracy'] * 100:.2f}%"
    )

    print(
        f"Fine-tuned validation accuracy: "
        f"{post_training_results['accuracy'] * 100:.2f}%"
    )

    print(
        f"Peak training GPU memory: "
        f"{peak_gpu_memory:.2f} GB"
    )

    print(
        f"Training time: "
        f"{training_seconds / 60:.2f} minutes"
    )

    print("\nSaved files:")
    print("Adapter:", FINAL_ADAPTER_DIR)
    print("Training log:", log_file_path)
    print("Summary:", summary_path)

    print("\nThe separate test dataset has not been used.")

    print("\nEXPERIMENT FINISHED.")

    del optimizer, scheduler, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
