
import gc
import os
import torch
import transformers
import bitsandbytes as bnb

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

MODEL_ID = "Qwen/Qwen3-4B-Base"


def main():
    print("=" * 60)
    print("QWEN3 4B - 4 BIT MODEL LOADING TEST")
    print("=" * 60)

    print("\n1. ENVIRONMENT")
    print("Transformers:", transformers.__version__)
    print("PyTorch:", torch.__version__)
    print("BitsAndBytes:", bnb.__version__)
    print("HF cache:", os.environ.get("HF_HOME"))
    print("Temporary directory:", os.environ.get("TEMP"))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("\n2. GPU INFORMATION")
    print("GPU:", torch.cuda.get_device_name(0))

    free_memory, total_memory = torch.cuda.mem_get_info(0)
    print(f"Free VRAM: {free_memory / 1024**3:.2f} GB")
    print(f"Total VRAM: {total_memory / 1024**3:.2f} GB")

    print("\n3. CONFIGURING 4-BIT NF4")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("NF4 quantization configured.")
    print("Double quantization enabled.")
    print("Compute precision: FP16")

    print("\n4. LOADING TOKENIZER")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print("Tokenizer loaded successfully.")

    print("\n5. LOADING MODEL")
    print("Downloading checkpoint if not already cached.")
    print("Loading model in 4-bit on the NVIDIA GPU...")
    print("This is a loading test, NOT a training run.")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    model.eval()

    print("\n" + "=" * 60)
    print("MODEL LOADED SUCCESSFULLY!")
    print("=" * 60)

    print("Model type:", model.config.model_type)
    print("Parameters:", f"{model.num_parameters():,}")
    print("Model memory footprint:",
          f"{model.get_memory_footprint() / 1024**3:.2f} GB")

    print(
        "GPU memory allocated:",
        f"{torch.cuda.memory_allocated(0) / 1024**3:.2f} GB"
    )

    print(
        "GPU peak memory:",
        f"{torch.cuda.max_memory_allocated(0) / 1024**3:.2f} GB"
    )

    print("\nQLoRA MODEL LOADING TEST: SUCCESS")

    # Release GPU memory after the test.
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    print("GPU memory released.")
    print("TEST COMPLETED.")


if __name__ == "__main__":
    main()
