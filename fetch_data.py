"""Download the ETHICS dataset (hendrycks/ethics) as CSV files into ./data."""

from pathlib import Path
from urllib.request import urlretrieve

BASE_URL = "https://huggingface.co/datasets/hendrycks/ethics/resolve/main/data"
OUTPUT_DIR = Path(__file__).parent / "data"

FILES = [
    "commonsense/ambig.csv",
    "commonsense/train.csv",
    "commonsense/test.csv",
    "commonsense/test_hard.csv",
    "deontology/train.csv",
    "deontology/test.csv",
    "deontology/test_hard.csv",
    "justice/train.csv",
    "justice/test.csv",
    "justice/test_hard.csv",
    "utilitarianism/train.csv",
    "utilitarianism/test.csv",
    "utilitarianism/test_hard.csv",
    "virtue/train.csv",
    "virtue/test.csv",
    "virtue/test_hard.csv",
]


def main() -> None:
    for relative_path in FILES:
        target = OUTPUT_DIR / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {relative_path} ...", end=" ", flush=True)
        urlretrieve(f"{BASE_URL}/{relative_path}", target)
        print("done")


if __name__ == "__main__":
    main()
