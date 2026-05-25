# ocr_simple.py - Using Ollama LLaVA for invoice text extraction
import ollama
import os

def extract_invoice_data(image_path):
    """Extract all text and specific fields from invoice image"""
    
    response = ollama.chat(
        model='llava:13b',
        messages=[
            {
                'role': 'user',
                'content': 'Extract all text from this image. Return only the extracted text and Give me No, Invoice Date, Dealler Code, Sale Order, Vender Code.',
                'images': [image_path]
            }
        ]
    )
    
    return response['message']['content']

def main():
    print("Invoice Data Extractor using LLaVA 13B")
    print("=" * 50)
    
    # Single image path input
    image_path = input("Enter image path: ").strip()
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"\nError: File not found - {image_path}")
        return
    
    # Check if image is readable
    if not os.access(image_path, os.R_OK):
        print(f"\nError: Cannot read file - {image_path}")
        return
    
    print(f"\nProcessing: {os.path.basename(image_path)}")
    print("Extracting invoice data...")
    print("-" * 50)
    
    try:
        # Extract data from invoice
        result = extract_invoice_data(image_path)
        
        # Display results
        print("\n" + "=" * 50)
        print("EXTRACTED INVOICE DATA:")
        print("=" * 50)
        print(result)
        print("=" * 50)
        
        # Optional save to file
        save_option = input("\nSave results to file? (y/n): ").lower()
        if save_option == 'y':
            output_file = input("Enter filename (default: invoice_data.txt): ").strip()
            if not output_file:
                output_file = "invoice_data.txt"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(result)
            print(f"\n✓ Results saved to: {output_file}")
        
    except Exception as e:
        print(f"\nError during extraction: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure Ollama is running: 'ollama serve'")
        print("2. Pull LLaVA model: 'ollama pull llava:13b'")
        print("3. Check if image is valid (JPG, PNG, etc.)")
        print("4. Try a smaller image if this one is very large")

if __name__ == "__main__":
    main()