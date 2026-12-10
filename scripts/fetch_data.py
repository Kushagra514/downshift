"""Fetch Banking77 (~390 KB) and, for M2c, the CLINC150 "plus" parquet files (~530 KB); verify checksums."""

import hashlib
import urllib.request

from downshift.data import RAW_DIR, fetch, load_splits

CLINC_REV = "refs%2Fconvert%2Fparquet"
CLINC = {
    "train": "30188119cf9f86fc9db27e1c22442d091cb5cb0913c9496f945fe11e7a02a28f",
    "validation": "fbd545b46c611c4a7ba4b48cae6c7f09bb5b59f33ff56206ad1cd366c85cdfaa",
    "test": "3e60e45b25bf86543aa5df8ba4fcc674114164e6184f0197690648c2908d0102",
}


def fetch_clinc() -> None:
    d = RAW_DIR / "clinc"
    d.mkdir(parents=True, exist_ok=True)
    for split, sha in CLINC.items():
        path = d / f"plus_{split}.parquet"
        if not path.exists():
            url = f"https://huggingface.co/datasets/clinc/clinc_oos/resolve/{CLINC_REV}/plus/{split}/0000.parquet"
            urllib.request.urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{path.name}: checksum mismatch")


if __name__ == "__main__":
    fetch()
    fetch_clinc()
    s = load_splits()
    print(
        f"train {len(s.train)}  val {len(s.val)}  test {len(s.test)}  "
        f"(dropped {s.n_dropped_overlap} train rows that duplicate test queries); CLINC150 transfer files ok"
    )
