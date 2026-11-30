"""Measure how well the whole verification pipeline works on labelled claims.
    python scripts/evaluate_verifier.py --csv data/eval_claims_sample.csv --no-kb
CSV columns: claim,label   (label = TRUE or FALSE).  Needs internet + the NLI model.
Use --no-kb for honest numbers, otherwise the answer may come from your own fact base."""
import argparse, json, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config, verifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.DATA_DIR / "eval_claims_sample.csv"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--no-kb", action="store_true")
    a = ap.parse_args()
    config.USE_KB = not a.no_kb

    df = pd.read_csv(a.csv).head(a.limit)
    df["label"] = df["label"].str.upper().str.strip()
    rows = []
    for i, r in df.iterrows():
        res = verifier.verify_claim(r["claim"])
        pred = {"SUPPORTED": "TRUE", "REFUTED": "FALSE"}.get(res["verdict"], "UNVERIFIED")
        top = next((e for e in res["evidence"] if e["stance"] != "neutral"), None)
        rows.append({"claim": r["claim"], "label": r["label"], "pred": pred, "verdict": res["verdict"],
                     "top_source": (top["publisher"] or top["title"]) if top else ""})
        print(f"[{i+1}/{len(df)}] {pred:10s} (truth {r['label']}) {r['claim'][:70]}")

    d = pd.DataFrame(rows)
    decided = d[d.pred != "UNVERIFIED"]
    tp = ((d.pred == "FALSE") & (d.label == "FALSE")).sum()
    fp = ((d.pred == "FALSE") & (d.label == "TRUE")).sum()
    fn = ((d.pred != "FALSE") & (d.label == "FALSE")).sum()
    out = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "csv": Path(a.csv).name, "use_kb": config.USE_KB,
           "n": len(d), "coverage": len(decided) / max(len(d), 1),
           "accuracy_decided": float((decided.pred == decided.label).mean()) if len(decided) else 0.0,
           "accuracy_overall": float((d.pred == d.label).mean()),
           "precision_false": float(tp / max(tp + fp, 1)), "recall_false": float(tp / max(tp + fn, 1)),
           "rows": rows}
    config.EVAL_PATH.parent.mkdir(exist_ok=True)
    config.EVAL_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nCoverage {out['coverage']:.0%} | accuracy on decided {out['accuracy_decided']:.1%} | "
          f"fake-claim precision {out['precision_false']:.1%} recall {out['recall_false']:.1%}")


if __name__ == "__main__":
    main()
