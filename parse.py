import os

import ollama
import json

def parse_receipt(image_path):
    prompt = """
You are a precise document extraction AI. Your task is to analyze images of receipts and extract structured data into valid JSON format. Follow the provided schema exactly. If a value is missing or illegible, use null.

Act as an OCR parser. Extract the details from this receipt image into a JSON object following this TypeScript type definition:

type Receipt = {
  store_name: string;
  timestamp: string; // Must be in RFC-3339 format (e.g., 2023-10-25T14:30:00Z)
  items: {
    name: string;
    cost: number;
  }[];
  total_sum: number;
}

Guidelines:
1. Ensure the store_name is the primary brand name.
2. Convert any dates and times found into a standardized RFC-3339 string. If no time is found, default to 12:00:00Z. If no time zone is found, omit it from the string.
3. The 'cost' for items should be a float, excluding currency symbols.
4. Return ONLY the raw JSON block.
    """

    response = ollama.generate(
        model='qwen3.5:9b',
        prompt=prompt,
        images=[image_path],
        format='json',
        options={'temperature': 0}
    )

    # The JSON data might be in 'response' or 'thinking' depending on the model/configuration.
    json_str = response['response'] if response['response'] else response.get('thinking', '')

    if not json_str:
        raise ValueError("Empty response from Ollama")

    return json.loads(json_str)

try:
    for file in os.listdir('receipts'):
        receipt_data = parse_receipt("receipts/" + file)
        print(f"Receipt Data for {file}:")
        print(json.dumps(receipt_data, indent=2))
        print("\n")
except Exception as e:
    print(f"Error parsing receipt: {e}")
