"""Label-free day features and scores against a home's train days.

trivial    six daily counts / times: n_events, night_events (00-06), active 15-min bins, distinct sensors,
           morning onset, last event. A detector that only looks at these learns no behaviour: the
           trivial floor of the circularity check.
reference  the trivial features plus log counts per (room, 4-hour block), scored by the most extreme
           |robust z| (v3 of the Phase 2 pilot).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .injections import morning_onset
from .rooms import rooms_of

TRIVIAL = ["n_events", "night_events", "active_bins_15m", "n_sensors", "morning_onset", "last_event"]


def day_trivial(df):
    s = (df["ts"] - df["ts"].dt.normalize()).dt.total_seconds().to_numpy()
    return [len(s), int((s < 6 * 3600).sum()), len(np.unique((s // 900).astype(int))), df["sensor"].nunique(),
            morning_onset(s), s.max() if len(s) else np.nan]


def day_room_block(df, rooms):
    ri = {x: k for k, x in enumerate(rooms)}
    r = pd.Series(rooms_of(df["sensor"].to_numpy())).map(ri).fillna(-1).astype(int).to_numpy()
    b = (df["ts"].dt.hour.to_numpy() // 4)
    m = np.zeros((len(rooms), 6)); ok = r >= 0
    np.add.at(m, (r[ok], b[ok]), 1)
    return np.log1p(m).ravel()


def features(df, rooms):
    return np.concatenate([day_trivial(df), day_room_block(df, rooms)])


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


class Scorer:
    """Label-free scores against train days, robust z per feature (median / 1.4826 MAD)."""

    def __init__(self, Ftr):
        self.med = np.nanmedian(Ftr, 0)
        mad = np.nanmedian(np.abs(Ftr - self.med), 0) * 1.4826
        sd = np.nanstd(Ftr, 0)
        self.scale = np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))

    def z(self, F):
        return np.abs((F - self.med) / self.scale)

    def trivial(self, F):
        return self.z(F)[:, :6]

    def reference(self, F):
        return np.nanmax(self.z(F), axis=1)       # v3: the single most extreme feature
