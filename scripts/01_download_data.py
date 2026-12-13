"""Download NFCorpus and SciFact (BEIR format) and the CMU Pronouncing Dictionary."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapterlab.paths import BEIR_URL, CMUDICT_PATH, CMUDICT_URL, RAW  # noqa: E402


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("nfcorpus", "scifact"):
        if (RAW / name / "corpus.jsonl").exists():
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading")
        with urllib.request.urlopen(BEIR_URL.format(name=name)) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(RAW)
    if not CMUDICT_PATH.exists():
        print("cmudict: downloading")
        urllib.request.urlretrieve(CMUDICT_URL, CMUDICT_PATH)
    else:
        print("cmudict: already present")


if __name__ == "__main__":
    main()
