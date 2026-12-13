from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
EMB_ROOT = DATA / "embeddings"
RESULTS_ROOT = ROOT / "results"

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
CMUDICT_PATH = RAW / "cmudict.dict"

DUMMY_TEST_DIR = "dummy_test"  # smoke test: fake embeddings + --quick profile


def results_dir(emb: str, quick: bool = False) -> Path:
    """results/<emb> for real runs; results/dummy_test for the fake-embedding smoke test."""
    if emb == "fake" and quick:
        return RESULTS_ROOT / DUMMY_TEST_DIR
    return RESULTS_ROOT / (emb + ("-quick" if quick else ""))
