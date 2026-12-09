"""Fetch Banking77 (~390 KB) from HuggingFace and verify checksums."""

from downshift.data import fetch, load_splits

if __name__ == "__main__":
    fetch()
    s = load_splits()
    print(
        f"train {len(s.train)}  val {len(s.val)}  test {len(s.test)}  "
        f"(dropped {s.n_dropped_overlap} train rows that duplicate test queries)"
    )
