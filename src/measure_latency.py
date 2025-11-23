import json
import time
import argparse
import statistics
import os
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from model import create_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    BASE_MODEL_NAME = "prajjwal1/bert-mini" 
    # NOTE: The hidden size of bert-tiny is 128, so the bi_lstm_dim must match.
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
        model_load_path = os.path.join(args.model_dir, "pytorch_model.bin")
        # This step should now succeed!
        model.load_state_dict(torch.load(model_load_path, map_location=args.device)) 
        
    except Exception as e:
        print(f"Failed to load custom model: {e}")
    model.to(args.device)
    model.eval()

    texts = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])

    if not texts:
        print("No texts found in input file.")
        return

    times_ms = []

    # warmup
    for _ in range(5):
        t = texts[0]
        enc = tokenizer(
            t,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            _ = model(input_ids=enc["input_ids"].to(args.device), attention_mask=enc["attention_mask"].to(args.device))

    for i in range(args.runs):
        t = texts[i % len(texts)]
        enc = tokenizer(
            t,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(input_ids=enc["input_ids"].to(args.device), attention_mask=enc["attention_mask"].to(args.device))
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)

    p50 = statistics.median(times_ms)
    times_sorted = sorted(times_ms)
    p95 = times_sorted[int(0.95 * len(times_sorted)) - 1]

    print(f"Latency over {args.runs} runs (batch_size=1):")
    print(f"  p50: {p50:.2f} ms")
    print(f"  p95: {p95:.2f} ms")


if __name__ == "__main__":
    main()
