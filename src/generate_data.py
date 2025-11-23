import json
import jsonlines
import random
import re
from faker import Faker

# --- CONFIGURATION ---
NUM_EXAMPLES = 1000 # Target 500-1000 for train
OUTPUT_FILE = "data/train.jsonl"
fake = Faker("en_US")
Faker.seed(random.randint(0, 10000)) # Seed Faker for reproducibility within runs

# Map common PII symbols to their 'spoken' representation
# Note: Removed " " as a key since spaces are handled by digit corruption
NOISE_MAP = {
    "@": [" at ", " at sign "],
    ".": [" dot ", " point ", " period "],
    "/": [" slash ", " over "],
    "-": [" dash ", " hyphen ", " minus ", " "],
    "(": [" ", " "], # Treat parentheses as optional noise
    ")": [" ", " "],
}
DIGIT_MAP = {
    '0': ['zero', 'oh'],
    '1': ['one', 'one'],
    '2': ['two', 'two'],
    '3': ['three', 'three'],
    '4': ['four', 'four'],
    '5': ['five', 'five'],
    '6': ['six', 'six'],
    '7': ['seven', 'seven'],
    '8': ['eight', 'eight'],
    '9': ['nine', 'nine'],
}


# --- NOISE FUNCTIONS ---

def _corrupt_digit_pii(pii_text):
    """Corrupts digits and symbols, replacing them with a mix of digits and spelled-out words/symbols."""
    result = ""
    # Strip common non-essential delimiters from PII before corruption
    clean_pii = re.sub(r'[\s()-]', '', pii_text)
    
    for char in clean_pii:
        if char.isdigit():
            # 70% chance to convert to spoken word/misrecognition, 30% chance to keep the digit
            if random.random() < 0.7:
                result += random.choice(DIGIT_MAP[char]) + " "
            else:
                result += char + " " # Keep the digit itself but add a space
        elif char in NOISE_MAP:
             # 60% chance to convert common separators/symbols to their spoken form
            if random.random() < 0.6:
                result += random.choice(NOISE_MAP[char])
            else:
                result += char
        else:
            # For letters in an EMAIL or DATE, apply light case corruption
            if random.random() < 0.2:
                result += char.lower()
            else:
                result += char
                
    # Remove excess spaces created by the digit replacement logic
    return " ".join(result.split()).strip()


def _corrupt_name(text):
    """Simulates minor misrecognition or non-canonical pronunciation."""
    text = text.lower().strip()
    # Simple substitution of common letters (e.g., homophones or STT misrecognition)
    replacements = {'e': 'i', 'a': 'u', 's': 'z', 'ph': 'f'}
    for k, v in replacements.items():
        if random.random() < 0.15: # 15% chance to apply
            text = text.replace(k, v)
    return text.capitalize().strip()


def _get_random_pii(label):
    """Generates a clean PII string based on the label."""
    if label == "PERSON_NAME":
        return fake.name()
    elif label == "PHONE":
        # Generate clean 10-digit number for consistent corruption
        return fake.numerify("##########")
    elif label == "EMAIL":
        return fake.email()
    elif label == "CREDIT_CARD":
        # Generates a realistic but fake CC number, typically 16 digits
        return fake.credit_card_number().replace(" ", "")
    elif label == "DATE":
        # Variety of date formats
        return fake.date_time_between(start_date="-10y", end_date="now").strftime(random.choice(["%B %d %Y", "%m/%d/%Y", "%d %B"]))
    elif label == "CITY":
        return fake.city()
    elif label == "LOCATION":
        return fake.address().split('\n')[0] # Use street address or landmark
    return ""


# --- MAIN GENERATION FUNCTION ---

def generate_example(utterance_id):
    """Generates one noisy STT example with corrected offsets."""

    # 1. Define sentence templates (STATIC)
    templates = [
        "my name is <PERSON_NAME> and my phone number is <PHONE> please.",
        "i was born on <DATE> and live in <CITY> near the <LOCATION> park.",
        "my email is <EMAIL> and the card number is <CREDIT_CARD>.",
        "can you contact <PERSON_NAME> at <EMAIL> regarding the <DATE> payment?",
        "we shipped the package to <LOCATION> in the city of <CITY> today.",
        "i repeat my card <CREDIT_CARD> and contact <PHONE>.",
        "<PERSON_NAME> confirmed <DATE> in <CITY>."
    ]
    template = random.choice(templates)
    
    # 2. Generate clean PII data for all placeholders (STATIC)
    clean_entities = {}
    placeholders = re.findall(r'<([A-Z_]+)>', template)
    for label in set(placeholders):
        clean_entities[label] = _get_random_pii(label)
    
    
    # 3. Pass 1: Build the clean_text and the entities list using reverse-order substitution (ROBUST)
    
    clean_text = template 
    entities = []
    
    placeholder_occurrences = []
    current_offset = 0
    while True:
        match_start = clean_text.find('<', current_offset)
        if match_start == -1:
            break
        match_end = clean_text.find('>', match_start)
        if match_end == -1:
            break
            
        placeholder_occurrences.append({
            "start": match_start,
            "end": match_end + 1,
            "label": clean_text[match_start+1:match_end]
        })
        current_offset = match_end + 1

    placeholder_occurrences.sort(key=lambda x: x["start"], reverse=True)

    # Apply substitutions on the clean_text string
    
    for ph in placeholder_occurrences:
        start_orig = ph["start"]
        end_orig = ph["end"]
        label = ph["label"]
        pii_value = clean_entities[label]

        # Substitute the placeholder with the PII value
        clean_text = clean_text[:start_orig] + pii_value + clean_text[end_orig:]
        
    # Since all labels are unique and substitution is done in reverse, the indices from the template hold for the clean_text
    # We re-find the entities' positions in the newly created clean_text
    
    entities = []
    current_offset = 0
    for label in placeholders:
        match_start = clean_text.find(clean_entities[label], current_offset)
        if match_start != -1:
            entities.append({
                 "start": match_start,
                 "end": match_start + len(clean_entities[label]),
                 "label": label,
            })
            current_offset = match_start + len(clean_entities[label])
    
    entities.sort(key=lambda x: x["start"])

    # 4. Pass 2: Apply STT Noise to PII and Finalize Offsets
    
    final_text = ""
    last_char_end_orig = 0
    new_entities = []
    
    # Iterate over the PII entities and process the surrounding text
    for entity in entities: 
        start_orig = entity["start"]
        end_orig = entity["end"]
        label = entity["label"]
        pii_span = clean_text[start_orig:end_orig]

        # 1. Append the noisy non-PII text that came before this entity
        non_pii_text = clean_text[last_char_end_orig:start_orig]
        final_text += non_pii_text.lower()
        
        # --- Apply Noise Logic to the PII span ---
        if label in ["PHONE", "CREDIT_CARD", "EMAIL", "DATE"]:
            # Apply common corruption to digit/symbol PII
            noisy_span = _corrupt_digit_pii(pii_span)
        elif label == "PERSON_NAME":
            # Apply misrecognition noise
            noisy_span = _corrupt_name(pii_span)
        else: # CITY, LOCATION (Apply minimal noise/lowercase)
            noisy_span = pii_span.lower()
        # ----------------------------------------

        # 2. Calculate new offset and append the noisy PII text
        new_start = len(final_text)
        final_text += noisy_span
        new_end = len(final_text)

        # 3. Record the final entity
        new_entities.append({
            "start": new_start,
            "end": new_end,
            "label": label
        })
        
        # 4. Update cursor position for the next non-PII segment
        last_char_end_orig = end_orig
    
    # 5. Append any remaining non-PII text after the last entity
    final_text += clean_text[last_char_end_orig:].lower()
    
    return {
        "id": f"utt_{utterance_id:04d}",
        "text": final_text,
        "entities": sorted(new_entities, key=lambda x: x["start"])
    }


def main():
    """Generates the data and writes it to a JSONL file."""
    
    # Generate Training Data
    train_data = [generate_example(i) for i in range(NUM_EXAMPLES)]
    
    # Generate Development Data (20% of training size)
    dev_data = [generate_example(i + NUM_EXAMPLES) for i in range(int(NUM_EXAMPLES * 0.2))]
    
    test_data = [generate_example(i + NUM_EXAMPLES + int(NUM_EXAMPLES * 0.2)) for i in range(int(NUM_EXAMPLES * 0.2))]

    # Write to file
    with jsonlines.open('data/train.jsonl', 'w') as writer:
        writer.write_all(train_data)
        
    with jsonlines.open('data/dev.jsonl', 'w') as writer:
        writer.write_all(dev_data)
        
    with jsonlines.open('data/test.jsonl', 'w') as writer:
        writer.write_all(test_data)
        
    # Example of a generated utterance:
    if train_data:
        print(f"--- Data Generation Complete ---")
        print(f"Generated {len(train_data)} training examples and {len(dev_data)} development examples.")
        print("\n--- Example Output (data/train.jsonl) ---")
        print(json.dumps(train_data[:2], indent=4))

if __name__ == "__main__":
    # Create data directory if it doesn't exist
    import os
    os.makedirs('data', exist_ok=True)
    main()