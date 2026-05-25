# ocr_simple.py - Using Ollama LLaVA on macOS
import ollama
import base64
import os

def extract_text_with_llava(image_path):
    """Extract text using LLaVA vision model (works on macOS)"""
    with open(image_path, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode()
    
    response = ollama.generate(
        model='llava:7b',
        prompt='Extract all text from this image. Return only the extracted text.',
        images=[image_data]
    )
    
    return response['response']

def main():
    image_path = input("Enter image path: ")
    if os.path.exists(image_path):
        text = extract_text_with_llava(image_path)
        print("\nExtracted Text:")
        print("-" * 40)
        print(text)
        print("-" * 40)
    else:
        print("File not found!")

if __name__ == "__main__":
    main()