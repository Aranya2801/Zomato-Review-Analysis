import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_SIZE = 0.2


def save_json(obj, name):
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2))
    print(f"-> {p.relative_to(ROOT)}")


def get_split():
    """Same deduplicated, stratified 80/20 split for every experiment."""
    from sklearn.model_selection import train_test_split
    from zomato.data import load_clean

    df = load_clean()
    tr, te = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)
    return tr.reset_index(drop=True), te.reset_index(drop=True)
