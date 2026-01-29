import argparse
import json
from pathlib import Path
from typing import List, Dict
import csv

import evaluate

# Optional: sentence-level metrics (comment out if not needed)
try:
    import sacrebleu
    HAVE_SACREBLEU = True
except Exception:
    HAVE_SACREBLEU = False


def read_lines(p: Path) -> List[str]:
    with p.open("r", encoding="utf-8") as f:
        return [ln.rstrip("\n\r") for ln in f]


def load_metrics():
    bleu = evaluate.load("bleu")
    meteor = evaluate.load("meteor")
    bertscore = evaluate.load("bertscore")
    return bleu, meteor, bertscore


def corpus_scores(preds: List[str], refs: List[str], bleu, meteor, bertscore) -> Dict[str, float]:
    # BLEU needs references as list of list(s)
    bleu_score = bleu.compute(predictions=preds, references=[[r] for r in refs])["bleu"]
    meteor_score = meteor.compute(predictions=preds, references=refs)["meteor"]
    b = bertscore.compute(predictions=preds, references=refs, lang="en")
    bert_f1 = float(sum(b["f1"]) / len(b["f1"])) if b["f1"] else 0.0
    return {
        "BLEU": float(bleu_score),
        "METEOR": float(meteor_score),
        "BERTScore_F1": bert_f1,
    }


def sentence_scores(preds: List[str], refs: List[str]) -> Dict[str, List[float]]:
    """
    Optional per-sentence metrics (BLEU and chrF) via sacrebleu if installed.
    These are useful for error analysis but not required.
    """
    out = {"BLEU": [], "chrF": []}
    if not HAVE_SACREBLEU:
        return out
    for p, r in zip(preds, refs):
        try:
            out["BLEU"].append(float(sacrebleu.sentence_bleu(p, [r]).score / 100.0))
            out["chrF"].append(float(sacrebleu.sentence_chrf(p, [r]).score / 100.0))
        except Exception:
            out["BLEU"].append(0.0)
            out["chrF"].append(0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, type=Path, help="Path to ground-truth English file.")
    ap.add_argument("--pred", required=True, nargs="+", type=Path,
                    help="One or more prediction files (aligned line-by-line with --ref).")
    ap.add_argument("--out_csv", type=Path, default=Path("comparisons.csv"),
                    help="Side-by-side CSV with reference and each prediction.")
    ap.add_argument("--out_metrics", type=Path, default=Path("metrics.json"),
                    help="JSON with corpus-level metrics per prediction file.")
    ap.add_argument("--lowercase", action="store_true",
                    help="Lowercase text before scoring (optional).")
    args = ap.parse_args()

    # Load data
    refs = read_lines(args.ref)
    if args.lowercase:
        refs = [r.lower() for r in refs]

    predictions_map: Dict[str, List[str]] = {}
    for p in args.pred:
        preds = read_lines(p)
        if len(preds) != len(refs):
            raise ValueError(f"Line count mismatch: {p} has {len(preds)} lines, but ref has {len(refs)}.")
        if args.lowercase:
            preds = [t.lower() for t in preds]
        predictions_map[p.stem] = preds

    # Load metrics
    bleu, meteor, bertscore = load_metrics()

    # Compute corpus-level scores
    metrics_out: Dict[str, Dict[str, float]] = {}
    for name, preds in predictions_map.items():
        scores = corpus_scores(preds, refs, bleu, meteor, bertscore)
        metrics_out[name] = scores
        print(f"{name}: BLEU={scores['BLEU']:.4f}  METEOR={scores['METEOR']:.4f}  BERTScore_F1={scores['BERTScore_F1']:.4f}")

    # Write side-by-side CSV
    fieldnames = ["id", "reference"] + [f"pred_{name}" for name in predictions_map.keys()]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(refs):
            row = {"id": i, "reference": r}
            for name, preds in predictions_map.items():
                row[f"pred_{name}"] = preds[i]
            w.writerow(row)

    # Optionally add per-sentence BLEU/chrF (if sacrebleu installed)
    if HAVE_SACREBLEU:
        per_sentence = {}
        for name, preds in predictions_map.items():
            per_sentence[name] = sentence_scores(preds, refs)
        metrics_out["_per_sentence_available"] = True
        # Keep per-sentence separate to avoid huge JSON; uncomment to include:
        # metrics_out["_per_sentence"] = per_sentence
    else:
        metrics_out["_per_sentence_available"] = False

    # Save metrics JSON
    with args.out_metrics.open("w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    print(f"\nSaved CSV to   : {args.out_csv}")
    print(f"Saved metrics to: {args.out_metrics}")
    if not HAVE_SACREBLEU:
        print("Tip: `pip install sacrebleu` to add sentence-level BLEU/chrF for error analysis.")


if __name__ == "__main__":
    main()
