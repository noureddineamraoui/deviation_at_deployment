"""Read one home of the CASAS free-living release (sensors mapped to room names, Zenodo 15708568).

Rows are `date,time,sensor,state[,label]` (comma-separated) or the same separated by spaces
(some older homes). Files are read in chunks of a million rows and stored in ~12 bytes per event,
so the largest homes (tens of millions of events) fit in Colab's memory.
"""
from __future__ import annotations

import os

import numpy as np  # noqa: F401
import pandas as pd
from pandas.api.types import union_categoricals

from .config import BEHAVIOURAL_STATES


def sniff_sep(path):
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.strip():
                return "," if "," in line else r"\s+"
    return ","


def rss_mb():
    """Current resident memory of this process, in MB (Linux only; 0 elsewhere)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        return 0.0


def _compact(chunk):
    """Turn one chunk of raw string columns into compact columns (~12 bytes a row)."""
    ts = pd.to_datetime(chunk["date"] + " " + chunk["time"], errors="coerce", format="ISO8601")
    out = pd.DataFrame({
        "ts": ts,
        "sensor": chunk["sensor"].astype("category"),
        "state": chunk["state"].str.strip().str.upper().astype("category"),
        "label": chunk["label"].astype("category"),
    })
    return out


def _concat_cat(frames, col):
    return union_categoricals([f[col].values for f in frames], ignore_order=True)


def load_events(path, chunksize=1_000_000):
    """Read an event file in chunks so peak memory stays bounded whatever its size.

    Only the first four fields and the first extra field (a label, if any) are kept.
    """
    sep = sniff_sep(path)
    names = ["date", "time", "sensor", "state", "label", "x2", "x3", "x4"]
    reader = pd.read_csv(path, sep=sep, header=None, names=names,
                         dtype=str, engine="c", skip_blank_lines=True,
                         on_bad_lines="skip", chunksize=chunksize)
    frames, n_raw = [], 0
    for chunk in reader:
        n_raw += len(chunk)
        frames.append(_compact(chunk))
        del chunk
    if not frames:
        df = pd.DataFrame({"ts": pd.Series([], dtype="datetime64[ns]"), "sensor": [], "state": [], "label": []})
    else:
        df = pd.DataFrame({
            "ts": pd.concat([f["ts"] for f in frames], ignore_index=True),
            "sensor": _concat_cat(frames, "sensor"),
            "state": _concat_cat(frames, "state"),
            "label": _concat_cat(frames, "label"),
        })
    del frames
    n_unparsed = int(df["ts"].isna().sum())
    df = df.dropna(subset=["ts"]).reset_index(drop=True)
    df["behavioural"] = df["state"].isin(BEHAVIOURAL_STATES)
    has_label = bool(df["label"].notna().any())
    if not has_label:
        df = df.drop(columns=["label"])
    meta = {"sep": "comma" if sep == "," else "whitespace", "rows_raw": n_raw,
            "rows_unparsed_ts": n_unparsed, "extra_column": "label" if has_label else None}
    return df, meta


def home_id(path) -> str:
    """'hh101.csv' -> 'hh101'."""
    import re
    from pathlib import Path
    return re.split(r"[._]", Path(path).name)[0]


def by_day(df: pd.DataFrame, days=None) -> dict:
    """Behavioural events of the given days as {day: DataFrame(ts, sensor, state)}, string columns."""
    d = df[df["behavioural"]][["ts", "sensor", "state"]].copy()
    d["sensor"] = d["sensor"].astype(str)
    d["state"] = d["state"].astype(str)
    d["day"] = d["ts"].dt.normalize()
    if days is not None:
        d = d[d["day"].isin(list(days))]
    return {k: g.drop(columns="day").reset_index(drop=True) for k, g in d.groupby("day")}
