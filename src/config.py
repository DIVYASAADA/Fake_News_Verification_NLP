"""Central configuration: paths, labels and training settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env():
    """Read KEY=VALUE lines from .env (no extra package needed)."""
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
HISTORY_PATH = DATA_DIR / "history_v2.csv"
SAMPLE_PATH = DATA_DIR / "sample_data.csv"

LABELS = {0: "FAKE", 1: "REAL"}   # 1 = REAL is the positive class
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 30000
MIN_WORDS = 15            # shorter inputs are too little to judge
UNCERTAIN_BELOW = 0.60    # confidence under this -> "UNCERTAIN"

# ---- Evidence gating: a verdict needs real evidence, not just a few known words
MIN_COVERAGE = 0.30       # share of meaningful words the model knows
MIN_TERMS = 3             # minimum words supporting the winning class
MIN_EVIDENCE = 0.30       # minimum summed word contribution for the winning class
SPOKEN_STRICTNESS = 1.5   # video/YouTube transcripts need 1.5x more evidence
SOURCE_PATH = DATA_DIR / "source_credibility.csv"

# ---- Claim verification (the core of the project)
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"  # trained on MNLI + FEVER-NLI + ANLI
MAX_CLAIMS = 4            # claims checked per article
NLI_MIN_PROB = 0.70       # an evidence sentence counts as SUPPORT only if NLI is at least this sure
NLI_REFUTE_PROB = 0.90    # contradiction is stricter: wrongly calling real content fake is the worse error
REL_MIN = 0.50            # share of the claim's meaningful words an evidence sentence must contain to be relevant
KB_MIN_SIM = 0.30         # curated-fact match threshold (was 0.12: far too loose)
FAKE_MIN_CLAIMS = 2       # LIKELY FAKE needs at least this many refuted claims (and a majority of decided ones)
DECIDE_MIN = 0.80         # weighted evidence needed to call a claim SUPPORTED / REFUTED
USE_KB = True             # local curated facts (data/knowledge_base.csv)
KB_PATH = DATA_DIR / "knowledge_base.csv"
EVAL_PATH = ROOT / "results" / "verifier_eval.json"
TRUST = {"factcheck": 1.2, "kb": 1.0, "wikipedia": 0.9, "news_trusted": 0.9, "news_unknown": 0.4}
GROUND_MIN = 0.75       # share of the claim's names that must appear in supporting evidence

# ---- Final REAL / FAKE decision (used when claim evidence alone is inconclusive)
TRUSTED_CHANNELS = ("india today", "ndtv", "bbc news", "the hindu", "times of india", "hindustan times",
                    "indian express", "reuters", "associated press", "al jazeera english", "dd news",
                    "cnn", "wion", "abp news", "aaj tak", "zee news", "news18", "republic world", "times now",
                    "the print", "pti news", "ani news", "sky news", "dw news", "france 24 english")

# ---- AI judge (searches the internet and decides REAL / FAKE)
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
LLM_MAX_SEARCHES = 6
