import pytest

from downshift.data import VAL_SIZE, raw_path, load_splits

pytestmark = pytest.mark.skipif(not raw_path("train").exists(), reason="run scripts/fetch_data.py first")


def test_splits_are_disjoint_and_sized():
    s = load_splits()
    assert len(s.val) == VAL_SIZE and len(s.test) == 3080
    assert len(s.train) + len(s.val) + s.n_dropped_overlap == 10003
    norm = lambda df: set(df["text"].str.lower().str.strip())
    assert not norm(s.train) & norm(s.test)
    assert not norm(s.val) & norm(s.test)


def test_splits_are_deterministic():
    a, b = load_splits(), load_splits()
    assert a.val["text"].tolist() == b.val["text"].tolist()
    assert a.train["label"].nunique() == a.val["label"].nunique() == 77
