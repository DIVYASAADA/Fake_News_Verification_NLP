"""Convert the LIAR dataset (train.tsv / test.tsv) into data/eval_claims.csv.
Download: LIAR dataset by William Yang Wang (search 'LIAR dataset UCSB liar_dataset.zip').
    python scripts/prepare_liar.py path/to/test.tsv
Mapping: true / mostly-true -> TRUE ; false / pants-fire / barely-true -> FALSE ; half-true is dropped."""
import sys
from pathlib import Path
import pandas as pd

src = Path(sys.argv[1])
df = pd.read_csv(src, sep="\t", header=None, usecols=[1, 2], names=["label", "claim"])
m = {"true": "TRUE", "mostly-true": "TRUE", "false": "FALSE", "pants-fire": "FALSE", "barely-true": "FALSE"}
df["label"] = df["label"].map(m)
df = df.dropna().sample(frac=1, random_state=1)
out = Path(__file__).resolve().parents[1] / "data" / "eval_claims.csv"
df.to_csv(out, index=False)
print("Saved", len(df), "claims to", out)
