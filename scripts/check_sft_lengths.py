
import json
import math
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Base"

FILES = {
    "TRAIN": "datasets/processed/crop_train_sft.jsonl",
    "VALIDATION": "datasets/processed/crop_validation_sft.jsonl",
}


def percentile(values, percentage):
    ordered = sorted(values)
    index = math.ceil((len(ordered) - 1) * percentage)
    return ordered[index]


def inspect_file(tokenizer, file_path, name):

    lengths = []
    target_lengths = []

    total_examples = 0
    invalid_examples = 0
    first_mismatch_reported = False

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            total_examples += 1

            record = json.loads(line)
            messages = record["messages"]

            # Convert the conversation into text first.
            # This is the same method used in our successful
            # QLoRA smoke test.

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

            # Tokenize both strings using the same method.

            prompt_ids = tokenizer(
                prompt_text,
                add_special_tokens=False,
            )["input_ids"]

            full_ids = tokenizer(
                full_text,
                add_special_tokens=False,
            )["input_ids"]

            # Confirm that the prompt is the beginning
            # of the complete training sequence.

            if full_ids[:len(prompt_ids)] != prompt_ids:

                invalid_examples += 1

                if not first_mismatch_reported:
                    print("\nTOKENIZATION MISMATCH DETECTED")
                    print("File:", file_path)
                    print("Line:", line_number)
                    print("Prompt token count:", len(prompt_ids))
                    print("Full token count:", len(full_ids))

                    mismatch_position = 0

                    for i, (a, b) in enumerate(
                        zip(prompt_ids, full_ids)
                    ):
                        if a != b:
                            mismatch_position = i
                            break

                    print("First mismatch position:", mismatch_position)

                    print(
                        "Prompt fragment:",
                        tokenizer.decode(
                            prompt_ids[
                                max(0, mismatch_position - 5):
                                mismatch_position + 10
                            ]
                        )
                    )

                    print(
                        "Full sequence fragment:",
                        tokenizer.decode(
                            full_ids[
                                max(0, mismatch_position - 5):
                                mismatch_position + 10
                            ]
                        )
                    )

                    first_mismatch_reported = True

                continue

            prompt_length = len(prompt_ids)
            full_length = len(full_ids)

            target_length = full_length - prompt_length

            if target_length <= 0:
                invalid_examples += 1
                continue

            lengths.append(full_length)
            target_lengths.append(target_length)

    print("\n" + "=" * 60)
    print(name, "DATASET")
    print("=" * 60)

    print("Total examples:", total_examples)
    print("Valid examples:", len(lengths))
    print("Invalid examples:", invalid_examples)

    if not lengths:
        print("\nNo valid tokenized examples were found.")
        print("Please share the diagnostic output above.")
        return

    print("\nSEQUENCE LENGTH STATISTICS")

    print("Minimum:", min(lengths))
    print("Median:", percentile(lengths, 0.50))
    print("95th percentile:", percentile(lengths, 0.95))
    print("99th percentile:", percentile(lengths, 0.99))
    print("Maximum:", max(lengths))

    print("\nASSISTANT ANSWER LENGTH")

    print("Minimum:", min(target_lengths))
    print("Maximum:", max(target_lengths))
    print("Average:", round(sum(target_lengths) / len(target_lengths), 2))

    print("\nEXAMPLES EXCEEDING TOKEN LIMITS")

    for limit in [384, 512, 768, 1024]:
        count = sum(length > limit for length in lengths)
        print(f"Above {limit} tokens: {count}")


def main():

    print("=" * 60)
    print("AGRICULTURAL SFT DATA LENGTH INSPECTION")
    print("=" * 60)

    print("\nLoading Qwen tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("Tokenizer loaded successfully.")

    for name, path in FILES.items():
        inspect_file(tokenizer, path, name)

    print("\nLENGTH INSPECTION COMPLETED.")


if __name__ == "__main__":
    main()
