"""Index alignment helpers shared by cv.py and metrics.py.

Team convention: every table is indexed by `guid` and row ORDER carries no
meaning. Code that consumes frames positionally (a feature matrix handed to
sklearn, two arrays subtracted elementwise) must therefore align by guid first,
not trust the order it happens to receive.

This lives in its own module so metrics.py never has to import from cv.py.
"""

from __future__ import annotations

import pandas as pd

MAX_EXAMPLES = 5


def _examples(values, n: int = MAX_EXAMPLES) -> str:
    vals = list(values)[:n]
    shown = ", ".join(repr(v) for v in vals)
    more = "" if len(list(values)) <= n else f", ... (+{len(list(values)) - n} more)"
    return f"[{shown}{more}]"


def describe_index_mismatch(name_a: str, index_a: pd.Index,
                            name_b: str, index_b: pd.Index) -> str | None:
    """Human-readable description of how two indexes differ, or None if the sets match.

    Only set membership is described: a pure reordering is not a mismatch under
    the team convention and is reported as None.
    """
    a, b = pd.Index(index_a), pd.Index(index_b)

    dup_a, dup_b = a[a.duplicated()], b[b.duplicated()]
    if len(dup_a):
        return f"{name_a} has {len(dup_a)} duplicated index value(s): {_examples(dup_a.unique())}"
    if len(dup_b):
        return f"{name_b} has {len(dup_b)} duplicated index value(s): {_examples(dup_b.unique())}"

    missing = a.difference(b)   # in a, absent from b
    extra = b.difference(a)     # in b, absent from a
    if len(missing) == 0 and len(extra) == 0:
        return None

    parts = [f"{name_a} and {name_b} do not cover the same guids"]
    if len(missing):
        parts.append(f"{len(missing)} guid(s) in {name_a} missing from {name_b}: "
                     f"{_examples(missing)}")
    if len(extra):
        parts.append(f"{len(extra)} guid(s) in {name_b} missing from {name_a}: "
                     f"{_examples(extra)}")
    parts.append(f"sizes: {name_a}={len(a)}, {name_b}={len(b)}")
    return "; ".join(parts)


def align_to_index(obj, index: pd.Index, name: str, ref_name: str = "df"):
    """Return `obj` reindexed onto `index`, or raise ValueError if it cannot be.

    - identical index, same order -> returned unchanged (no copy, no reindex);
    - same guids in a different order -> reindexed to `index`;
    - different guids, or duplicates -> ValueError naming the counts and examples.

    Accepts a DataFrame or a Series.
    """
    if not isinstance(obj, (pd.DataFrame, pd.Series)):
        raise ValueError(
            f"{name} must be a pandas DataFrame or Series to be aligned by guid, "
            f"got {type(obj).__name__}"
        )
    target = pd.Index(index)
    if obj.index.equals(target):
        return obj

    problem = describe_index_mismatch(ref_name, target, name, obj.index)
    if problem is not None:
        raise ValueError(problem)

    # same set, different order: the convention says order is not meaningful
    return obj.reindex(target)
