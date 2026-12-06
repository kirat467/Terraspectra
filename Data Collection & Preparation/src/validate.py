"""Quality checks for the final dataset."""
import numpy as np


def validate_dataset(X, y, idx):
    """Raise AssertionError if X has NaN/inf or if the splits overlap."""
    assert not np.isnan(X).any(), "X contains NaN"
    assert not np.isinf(X).any(), "X contains inf"
    tr, va, te = set(idx["train"]), set(idx["val"]), set(idx["test"])
    assert not (tr & va or tr & te or va & te), "Splits overlap (leakage)"
    print("OK: no NaN/inf, no split overlap")
    if y is not None:
        for s, ids in idx.items():
            vals, cnt = np.unique(y[ids], return_counts=True)
            print(s, dict(zip(vals.tolist(), cnt.tolist())))
