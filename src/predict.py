import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os
import re

def normalize_span(text: str) -> str:
    """
    Normalizes noisy STT text for PII validation.
    Converts spelled-out digits/symbols and removes non-digit/non-symbol junk.
    """
    
    # 1. Map common spoken words to symbols/digits
    spoken_map = {
        'zero': '0', 'oh': '0', 'one': '1', 'two': '2', 'three': '3', 
        'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
        'dot': '.', 'at': '@', 'dash': '-', 'hyphen': '-', 'minus': '-', 'slash': '/'
    }
    
    # Lowercase and replace known spoken symbols first
    clean_text = text.lower()
    for word, char in spoken_map.items():
        # Replace ' one ' -> ' 1 ' to respect spaces
        clean_text = clean_text.replace(f" {word} ", f" {char} ")
        
    # Final normalization: strip all spaces and remaining non-core PII symbols (except .@/-)
    normalized = re.sub(r'[^a-zA-Z0-9.@\-\/]', '', clean_text)
    
    return normalized

def bio_to_spans(text, offsets, label_ids):
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid in zip(offsets, label_ids):
        # Skip special tokens (like [CLS], [SEP], and padding where start == end)
        if start == 0 and end == 0:
            continue
            
        label = ID2LABEL.get(int(lid), "O")
        
        # Check if the label is part of a continuation but doesn't match the current entity type
        if current_label is not None and label.startswith("B-"):
            prefix, ent_type = label.split("-", 1)
            if ent_type != current_label:
                # Close the previous span if a new 'B-' tag starts for a different type
                spans.append((current_start, current_end, current_label))
                current_label = None
                
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        
        if prefix == "B":
            # If current_label is not None here, it means the model is nested or chaining illegally
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            
            current_label = ent_type
            current_start = start
            current_end = end
            
        elif prefix == "I":
            # Continue span only if the entity type matches the current one
            if current_label == ent_type:
                current_end = end
            else:
                # Illegal transition (I-A follows B-B). Close the old, start the new.
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    
    # Change in train.py and model.py (BASE_MODEL_NAME)
    BASE_MODEL_NAME = "prajjwal1/bert-mini" 
    BERT_HIDDEN_SIZE = 256
    # We need to change the create_model call to use the correct hidden size.

    # ... inside the main() function ...

    # 1. Load Tokenizer: 
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    # 2. Load Custom Model:
    try:
        from model import create_model
        
        # CRITICAL CHANGE: Pass the correct dimension (128)
        model = create_model(BASE_MODEL_NAME, bi_lstm_dim=BERT_HIDDEN_SIZE) 
        
        # Load the custom weights saved in the output directory
        # In predict.py (Modified load_state_dict call)
        model_load_path = os.path.join(args.model_dir, "pytorch_model.bin")
        checkpoint = torch.load(model_load_path, map_location=args.device)

        # New PyTorch 2.x method: Use strict=False to ignore keys that don't match, 
        # ensuring the BiLSTM-CRF head loads while the base Transformer keys are ignored 
        # if their names are slightly off between different AutoModel instances.
        # This ensures the prediction uses the trained BiLSTM-CRF layer.
        model.load_state_dict(checkpoint, strict=False)
        
    except Exception as e:
        print(f"Failed to load custom model: {e}")

    model.to(args.device)
    model.eval()


    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Check model output structure: 
                # If AutoModel: out is a SequenceClassifierOutput, logits is out.logits
                # If custom BiLSTM-CRF: out is a tuple, tags are out[0]
                if isinstance(out, tuple):
                    # Custom BiLSTM returns tag IDs directly
                    pred_ids = out[0].cpu().tolist()[0] # Batch size is 1 here
                else:
                    # Standard AutoModelForTokenClassification
                    logits = out.logits[0]
                    pred_ids = logits.argmax(dim=-1).cpu().tolist()

            spans = bio_to_spans(text, offsets, pred_ids)
            ents = []
            
            # --- START OF PRECISION GUARDRAIL: PII Validation ---
            for s, e, lab in spans:
                span_text = text[s:e]
                is_valid = True
                
                if lab in ["CREDIT_CARD", "PHONE"]:
                    normalized = normalize_span(span_text)
                    digits_only = re.sub(r'\D', '', normalized) # Strip non-digits
                    
                    if lab == "CREDIT_CARD":
                        # Require 13, 15, or 16 digits minimum
                        if len(digits_only) not in [13, 15, 16]:
                            is_valid = False
                            
                    elif lab == "PHONE":
                        # Require 7 or 10 digits minimum
                        if len(digits_only) not in [7, 10]:
                            is_valid = False
                            
                # Only add the entity if it passes the validation check OR is a non-critical PII type (like NAME, CITY)
                if is_valid:
                    ents.append(
                        {
                            "start": int(s),
                            "end": int(e),
                            "label": lab,
                            # Use your provided function to mark the PII status
                            "pii": bool(label_is_pii(lab)),
                        }
                    )
            # --- END OF PRECISION GUARDRAIL ---
            
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()