# ocr_simple.py - Using Ollama Vision Model on macOS
import ollama
import os
import json

def extract_text_with_llava(image_path):
    """Extract text using vision model with JSON output"""

    prompt = """
    Extract all text from this image.

    Return ONLY valid JSON in this format:

    {
        "allText": "full extracted text here",
        "data": {
            "no": "",
            "invoiceDate": "",
            "dealerCode": "",
            "saleOrder": "",
            "vendorCode": ""
        }
    }

    Rules:
    - Return valid JSON only
    - No markdown
    - No explanation
    - If value not found return empty string
    """

    response = ollama.chat(
        model='gemma4',
        messages=[
            {
                'role': 'user',
                'content': prompt,
                'images': [image_path]
            }
        ]
    )

    return response['message']['content']


def main():
    image_path = input("Enter image path: ")

    if not os.path.exists(image_path):
        print("File not found!")
        return

    try:
        result = extract_text_with_llava(image_path)

        # Convert string JSON to Python object
        json_result = json.loads(result)

        print("\nOCR Result:")
        print("-" * 40)

        # Pretty print JSON
        print(json.dumps(json_result, indent=4, ensure_ascii=False))

        print("-" * 40)

    except json.JSONDecodeError:
        print("Model did not return valid JSON")
        print(result)

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()