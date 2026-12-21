
import os

# Avoid optional Hub kernel downloads; use standard PyTorch operations.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import gc
import json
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

MODEL_ID = "Qwen/Qwen3-4B-Base"

TRAIN_FILE = "datasets/processed/crop_train_sft.jsonl"

ADAPTER_OUTPUT = "models/qlora_smoke_test_adapter"

MAX_LENGTH = 512


def load_one_training_example():
    """Read one prepared SFT example from the training JSONL file."""

    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(
            f"Training data not found: {TRAIN_FILE}"
        )

    with open(TRAIN_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                break
        else:
            raise ValueError("The training JSONL file is empty.")

    messages = record.get("messages")

    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(
            "Expected a messages list containing prompt and answer."
        )

    if messages[-1].get("role") != "assistant":
        raise ValueError(
            "The last message must be the assistant's target answer."
        )

    return record, messages


def main():
    print("=" * 65)
    print("QWEN3 QLORA INFERENCE + TRAINING SMOKE TEST")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("\nGPU:", torch.cuda.get_device_name(0))
    free_memory, total_memory = torch.cuda.mem_get_info(0)

    print(f"Free VRAM before loading: {free_memory / 1024**3:.2f} GB")
    print(f"Total VRAM: {total_memory / 1024**3:.2f} GB")

    # ---------------------------------------------------------
    # PHASE 1: LOAD TOKENIZER AND QUANTIZED MODEL
    # ---------------------------------------------------------

    print("\nPHASE 1: LOADING MODEL")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if not tokenizer.chat_template:
        raise RuntimeError(
            "The tokenizer does not have a chat template."
        )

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

    print("Quantized Qwen3 model loaded.")

    # ---------------------------------------------------------
    # PHASE 2: INFERENCE TEST
    # ---------------------------------------------------------

    print("\nPHASE 2: TESTING TEXT GENERATION")

    model.eval()

    messages = [
        {
            "role": "user",
            "content": (
                "Explain in simple terms why soil nitrogen, "
                "phosphorus, potassium, pH, rainfall and "
                "temperature matter when selecting a crop. "
                "Keep the answer under 100 words."
            ),
        }
    ]

    inference_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    inference_inputs = {
        key: value.to("cuda")
        for key, value in inference_inputs.items()
        if isinstance(value, torch.Tensor)
    }

    with torch.inference_mode():
        generated = model.generate(
            **inference_inputs,
            max_new_tokens=100,
            do_sample=False,
        )

    input_length = inference_inputs["input_ids"].shape[1]

    answer = tokenizer.decode(
        generated[0][input_length:],
        skip_special_tokens=True,
    )

    print("\nMODEL RESPONSE:")
    print("-" * 50)
    print(answer)
    print("-" * 50)

    del inference_inputs, generated
    gc.collect()
    torch.cuda.empty_cache()

    print("\nInference test completed.")

    # ---------------------------------------------------------
    # PHASE 3: LOAD ONE SFT TRAINING EXAMPLE
    # ---------------------------------------------------------

    print("\nPHASE 3: PREPARING ONE TRAINING EXAMPLE")

    record, messages = load_one_training_example()

    prompt_messages = messages[:-1]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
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

    encoded = tokenizer(
        full_text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH,
    )

    full_ids = encoded["input_ids"][0].tolist()

    # Confirm that the prompt is the beginning of the full sequence.
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "Prompt and full conversation tokenization do not align. "
            "No training was performed."
        )

    if len(prompt_ids) >= len(full_ids):
        raise ValueError(
            "No assistant answer tokens remain after the prompt."
        )

    input_ids = encoded["input_ids"].to("cuda")
    attention_mask = encoded["attention_mask"].to("cuda")

    # Calculate loss only on the assistant's answer.
    labels = input_ids.clone()
    labels[:, :len(prompt_ids)] = -100
    labels[attention_mask == 0] = -100

    target_tokens = int((labels != -100).sum().item())

    print("Training example loaded.")
    print("Source row ID:", record.get("source_row_id", "Not available"))
    print("Total sequence tokens:", input_ids.shape[1])
    print("Prompt tokens:", len(prompt_ids))
    print("Assistant target tokens:", target_tokens)

    # ---------------------------------------------------------
    # PHASE 4: PREPARE QLORA
    # ---------------------------------------------------------

    print("\nPHASE 4: PREPARING MODEL FOR QLORA")

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
    )

    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.train()

    model.print_trainable_parameters()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError("No trainable LoRA parameters were found.")

    # ---------------------------------------------------------
    # PHASE 5: ONE TRAINING STEP
    # ---------------------------------------------------------

    print("\nPHASE 5: RUNNING ONE TRAINING STEP")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=1e-4,
        weight_decay=0.0,
    )

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    loss = outputs.loss

    print("Training loss:", loss.item())

    if not torch.isfinite(loss):
        raise RuntimeError("Training loss is not finite.")

    loss.backward()

    # Confirm that gradients reached the LoRA parameters.
    gradient_sum = sum(
        parameter.grad.detach().abs().sum().item()
        for parameter in trainable_parameters
        if parameter.grad is not None
    )

    if gradient_sum <= 0:
        raise RuntimeError(
            "No non-zero gradients found in LoRA parameters."
        )

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        trainable_parameters,
        max_norm=1.0,
    )

    optimizer.step()

    print("Gradient sum:", gradient_sum)
    print("Gradient norm:", float(gradient_norm))
    print("Optimizer update completed.")

    # ---------------------------------------------------------
    # PHASE 6: SAVE TEST ADAPTER
    # ---------------------------------------------------------

    print("\nPHASE 6: SAVING TEST ADAPTER")

    os.makedirs(ADAPTER_OUTPUT, exist_ok=True)
    model.save_pretrained(ADAPTER_OUTPUT)

    print("Adapter saved to:", ADAPTER_OUTPUT)

    torch.cuda.synchronize()

    print("\nGPU MEMORY REPORT")
    print(
        "Current allocated:",
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB",
    )
    print(
        "Peak allocated:",
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
    )
    print(
        "Reserved:",
        f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB",
    )

    print("\n" + "=" * 65)
    print("QLORA SMOKE TEST SUCCESSFUL")
    print("Inference, LoRA gradients and one optimizer update completed.")
    print("This is NOT the full training run.")
    print("=" * 65)

    del outputs, model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    print("GPU memory released.")


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        print("\nGPU OUT OF MEMORY.")
        print(
            "The model loaded, but this training configuration "
            "exceeded available VRAM."
        )
        raise
