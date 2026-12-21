
import requests
import json
import sys

# ==========================================
# CONFIGURATION
# ==========================================

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME = "qwen3:4b"


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\nTesting Windows Python - Ollama connection\n")

    # 1. Check Ollama API
    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=10
        )

        response.raise_for_status()

    except requests.exceptions.RequestException as error:

        print("Ollama connection failed.")
        print("Error:", error)
        sys.exit(1)

    # 2. Check model availability
    models = [
        model["name"]
        for model in response.json().get("models", [])
    ]

    if MODEL_NAME not in models:
        print("Qwen model not found.")
        print("Available models:", models)
        sys.exit(1)

    print("Qwen 3 4B found successfully.")

    # 3. Prepare chat request
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict JSON API. "
                    "Return only a valid JSON object with "
                    "one key named status and value connected."
                )
            },
            {
                "role": "user",
                "content": "Confirm the connection."
            }
        ],
        "think": False,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 128
        }
    }

    # 4. Send request
    print("\nSending request to Qwen...\n")

    try:

        chat_response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=300
        )

        chat_response.raise_for_status()

        result = chat_response.json()

    except requests.exceptions.RequestException as error:

        print("Chat request failed.")
        print("Error:", error)
        sys.exit(1)

    # 5. Extract model response
    message = result.get("message", {})
    content = message.get("content", "")

    print("MODEL:", result.get("model"))
    print("COMPLETION:", result.get("done_reason"))

    print("\nRAW MODEL RESPONSE:")
    print(content)

    # 6. Validate JSON response
    try:

        parsed = json.loads(content)

        if parsed.get("status") == "connected":

            print("\nWINDOWS PYTHON - OLLAMA TEST PASSED!")

        else:

            print("\nUnexpected JSON response.")

    except (json.JSONDecodeError, AttributeError):

        print("\nResponse was not valid JSON.")

    print("\nTest completed.")


if __name__ == "__main__":
    main()
