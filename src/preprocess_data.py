import jsonlines
import re
import os

# [Include all SYMBOL_REPLACEMENTS and DIGIT_REPLACEMENTS definitions here]

# --- Noise Preprocessing Functions (Identical to your final provided code) ---
SYMBOL_REPLACEMENTS = {
    r'\s+at\s+sign\s+': '@', r'\s+at\s+': '@', r'\s+dot\s+': '.', r'\s+slash\s+': '/', 
    r'\s+hyphen\s+': '-', r'\s+dash\s+': '-', r'\s+point\s+': '.', r'\s+space\s+': ' ', 
    r'\s+period\s+': '.',
}
DIGIT_REPLACEMENTS = {
    r'\s+zero\s+': '0', r'\s+oh\s+': '0', r'\s+one\s+': '1', r'\s+two\s+': '2', 
    r'\s+three\s+': '3', r'\s+four\s+': '4', r'\s+five\s+': '5', r'\s+six\s+': '6', 
    r'\s+seven\s+': '7', r'\s+eight\s+': '8', r'\s+nine\s+': '9',
}

def apply_noise_preprocessing(text):
    text = text.lower()
    for pattern, replacement in SYMBOL_REPLACEMENTS.items():
        text = re.sub(pattern, replacement, text)
        
    temp_text = " " + text + " " 
    for pattern, replacement in DIGIT_REPLACEMENTS.items():
        temp_text = re.sub(pattern, replacement, temp_text, flags=re.IGNORECASE)
        
    text = temp_text.strip()
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text) # Merge spaces between digits
    text = re.sub(r'\s\s+', ' ', text) 
    
    return text

# --- CRITICAL ALIGNMENT FUNCTION ---
def preprocess_jsonl_file(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        return

    cleaned_data = []
    print(f"Reading from: {input_path}")
    
    with jsonlines.open(input_path, 'r') as reader:
        for obj in reader:
            original_text = obj['text']
            
            # Create a character-to-character map to track index shifts
            # Key: Index in cleaned_text, Value: Index in original_text
            mapping = {} 
            cleaned_text = ""
            
            # --- Custom processing to create the map while cleaning ---
            # NOTE: This complex logic is simplified by relying on the 're-aligner' below, 
            # but for a quick fix, we use a slower but reliable method.
            
            # Instead of complex character-by-character mapping, we use a simple and reliable 
            # method for PII spans: Re-extract the PII span from the *original* text and 
            # find its position in the *cleaned* text.
            
            cleaned_text = apply_noise_preprocessing(original_text)
            new_entities = []
            
            for entity in obj['entities']:
                original_span_text = original_text[entity['start']:entity['end']]
                
                # Apply the same cleaning to the PII span itself
                cleaned_span_text = apply_noise_preprocessing(original_span_text)

                # Now, find the location of this cleaned span in the fully cleaned text
                # We use the original index as a starting point to search to maintain order
                search_start_index = 0
                if new_entities:
                    # Start searching after the previous entity's end to ensure order
                    search_start_index = new_entities[-1]['end'] 
                
                new_start = cleaned_text.find(cleaned_span_text, search_start_index)
                
                # Fallback check (if entity is part of the sentence structure but not PII)
                if new_start == -1:
                    # If the entity can't be found (e.g., non-PII words that changed), we skip or try to approximate.
                    # Given the PII focus, skipping is the safest for now if the span is not PII.
                    print(f"Warning: Could not align entity {entity['label']} in utterance {obj['id']}.")
                    continue 

                new_entities.append({
                    'start': new_start,
                    'end': new_start + len(cleaned_span_text),
                    'label': entity['label']
                })

            obj['text'] = cleaned_text
            obj['entities'] = sorted(new_entities, key=lambda x: x['start'])

            cleaned_data.append(obj)

    with jsonlines.open(output_path, 'w') as writer:
        writer.write_all(cleaned_data)
        
    print(f"Successfully wrote {len(cleaned_data)} examples to: {output_path}")

# [Include the __main__ block here, identical to your code]
if __name__ == "__main__":
    train_input = 'data/train.jsonl'
    dev_input = 'data/dev.jsonl'
    train_output = 'data/train_cleaned.jsonl'
    dev_output = 'data/dev_cleaned.jsonl'
    
    preprocess_jsonl_file(train_input, train_output)
    preprocess_jsonl_file(dev_input, dev_output)
    
    print("\n--- Data Preprocessing Complete ---")
    print("Use data/train_cleaned.jsonl and data/dev_cleaned.jsonl for training.")