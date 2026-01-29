import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import evaluate

# ---------------------------
# Configurable: choose models
# ---------------------------
MODELS: Dict[str, str] = {
    "MarianMT": "Helsinki-NLP/opus-mt-vi-en",
    "NLLB_600M": "facebook/nllb-200-distilled-600M",
    "mBART50": "facebook/mbart-large-50-many-to-many-mmt",
    # Add/remove models as needed
}

# NLLB and mBART language codes
LANG_CODES = {
    "facebook/nllb-200-distilled-600M": {"src": "vie_Latn", "tgt": "eng_Latn"},
    "facebook/mbart-large-50-many-to-many-mmt": {"src": "vi_VN", "tgt": "en_XX"},
}

# ---------------------------
# Helpers
# ---------------------------
def read_lines(p: Path) -> List[str]:
    with p.open("r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n\r") for ln in f]
    return lines

def chunked(xs: List[str], size: int):
    for i in range(0, len(xs), size):
        yield xs[i:i+size]

def build_pipeline(model_id: str, device: str = "cpu"):
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    is_cuda = (device == "cuda" and torch.cuda.is_available())
    pipe_kwargs = {"model": mdl, "tokenizer": tok, "device": 0 if is_cuda else -1}

    # NLLB & mBART require lang codes
    if model_id in LANG_CODES:
        codes = LANG_CODES[model_id]
        if "nllb" in model_id.lower():
            return pipeline(
                "translation",
                src_lang=codes["src"],
                tgt_lang=codes["tgt"],
                **pipe_kwargs
            )
        elif "mbart" in model_id.lower():
            tok.src_lang = codes["src"]
            # set forced_bos_token_id to target lang
            forced_bos_id = tok.lang_code_to_id[codes["tgt"]]
            return pipeline(
                "translation",
                **pipe_kwargs,
                forced_bos_token_id=forced_bos_id
            )

    # MarianMT and others
    return pipeline("translation", **pipe_kwargs)

def translate_batch(translator, batch: List[str], max_new_tokens: int = 256) -> List[str]:
    outputs = translator(batch, max_new_tokens=max_new_tokens)
    # HF returns list[dict] or list[list[dict]] depending on batching – normalize:
    result = []
    for o in outputs:
        if isinstance(o, list):
            result.append(o[0]["translation_text"])
        else:
            result.append(o["translation_text"])
    return result

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vi", required=True, type=Path, help="Path to Vietnamese source file (one sentence per line).")
    ap.add_argument("--ref", required=True, type=Path, help="Path to ground-truth English file (same line count).")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                    choices=["cpu", "cuda"])
    ap.add_argument("--out_csv", type=Path, default=Path("translations_vi_en.csv"))
    ap.add_argument("--out_metrics", type=Path, default=Path("metrics_vi_en.json"))
    args = ap.parse_args()

    src = read_lines(args.vi)
    ref = read_lines(args.ref)
    assert len(src) == len(ref), "Source and reference files must have the same number of lines."

    # Load metrics
    bleu = evaluate.load("bleu")
    meteor = evaluate.load("meteor")
    bertscore = evaluate.load("bertscore")

    # Prepare outputs
    per_model_predictions: Dict[str, List[str]] = {name: [] for name in MODELS}
    metrics: Dict[str, Dict[str, float]] = {}

    # Translate with each model
    for name, model_id in MODELS.items():
        print(f"\n=== Translating with {name} ({model_id}) on {args.device} ===")
        translator = build_pipeline(model_id, device=args.device)
        preds: List[str] = []
        for batch in chunked(src, args.batch_size):
            preds.extend(translate_batch(translator, batch))
        per_model_predictions[name] = preds

        # Evaluate
        # BLEU expects references as list of list(s) (to allow multiple refs)
        bleu_score = bleu.compute(predictions=preds, references=[[r] for r in ref])["bleu"]
        meteor_score = meteor.compute(predictions=preds, references=ref)["meteor"]
        # BERTScore: lang="en" since target is English
        b = bertscore.compute(predictions=preds, references=ref, lang="en")
        bert_f1 = float(sum(b["f1"]) / len(b["f1"])) if len(b["f1"]) else 0.0

        metrics[name] = {
            "BLEU": float(bleu_score),
            "METEOR": float(meteor_score),
            "BERTScore_F1": bert_f1,
        }
        print(f"{name} -> BLEU: {bleu_score:.4f}, METEOR: {meteor_score:.4f}, BERTScore F1: {bert_f1:.4f}")

    # Write a side-by-side CSV
    fieldnames = ["id", "vi", "en_ref"] + [f"pred_{m}" for m in MODELS]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, (s, r) in enumerate(zip(src, ref)):
            row = {"id": i, "vi": s, "en_ref": r}
            for m in MODELS:
                row[f"pred_{m}"] = per_model_predictions[m][i]
            writer.writerow(row)

    # Write metrics JSON
    with args.out_metrics.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSaved translations CSV to: {args.out_csv}")
    print(f"Saved metrics JSON to:     {args.out_metrics}")

if __name__ == "__main__":
    main()
