"""Deviation injection engine (Phase 2 on).

Works on one home's events, one calendar day at a time. Six families x three sizes x two variants:

  raw            the deviation as it would happen (the day's event count may change)
  count_matched  the same deviation plus compensating removals / additions elsewhere on the same day,
                 so the day's total count is unchanged (removes the "more activity" shortcut)

Families. Sizes small / medium / large = 1 / 2 / 3 x the home's own day-to-day spread (train days) of
what the family changes, except omission and spatial, which are shares of the day (config.SHARE_MAGS):
  timing_shift   everything from the morning onset to 12:00 delayed
  duration       one daytime bout in a non-bedroom room lengthened
  omission       a contiguous share of the target room's events removed (1/3, 2/3, all)
  night          a daytime stretch copied into 01:00-04:00
  spatial        a contiguous share of the day's events moved to other rooms (10, 20, 40 %)
  drift          the timing shift rising linearly over a 14-day ramp

timing_shift, spatial and drift keep the count by construction; their two variants are identical.
History: v1 used fixed minutes and 05:00-12:00; v2 home-scaled sizes; v3 (this) the morning onset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (COUNT_PRESERVING, DRIFT_RAMP_DAYS, FAMILIES, MULT, PREVALENCE,  # noqa: F401
                     SCALE_CLIP, SHARE_MAGS)
from .rooms import rooms_of, sensor_room


# ---------------------------------------------------------------- per-home context
class HomeContext:
    """What the injections need to know about a home, learned from TRAIN days only."""

    def __init__(self, train_days):
        ev = pd.concat(train_days.values(), ignore_index=True)
        ev["room"] = ev["sensor"].map(sensor_room)
        rc = ev["room"].value_counts()
        self.rooms = list(rc.index)
        non_bed = [r for r in rc.index if not r.startswith("Bedroom")]
        self.target_room = non_bed[0] if non_bed else rc.index[0]
        # most frequent sensor in each room, used when events are moved to a room
        self.room_sensor = ev.groupby("room")["sensor"].agg(lambda s: s.value_counts().index[0]).to_dict()


# ---------------------------------------------------------------- helpers on one day
def _secs(day_df):
    t = day_df["ts"]
    return (t - t.dt.normalize()).dt.total_seconds().to_numpy()


def _rebuild(day0, secs, sensors, states):
    order = np.argsort(secs, kind="stable")
    secs = np.clip(np.asarray(secs, float)[order], 0, 86399.999)
    return pd.DataFrame({"ts": day0 + pd.to_timedelta(secs, unit="s"),
                         "sensor": np.asarray(sensors, object)[order],
                         "state": np.asarray(states, object)[order]})


def _remove_random(secs, sens, stat, n, rng, protect=None):
    """Remove n events chosen at random, never from the protected index set."""
    idx = np.arange(len(secs))
    if protect is not None:
        idx = np.setdiff1d(idx, protect)
    n = min(n, len(idx))
    if n <= 0:
        return secs, sens, stat
    drop = rng.choice(idx, size=n, replace=False)
    keep = np.setdiff1d(np.arange(len(secs)), drop)
    return secs[keep], sens[keep], stat[keep]


def _add_copies(secs, sens, stat, n, rng, exclude_rooms=(), window=(6 * 3600, 22 * 3600)):
    """Add n copies of random existing daytime events from other rooms, jittered by up to 60 s."""
    rooms = rooms_of(sens)
    pool = np.where((secs >= window[0]) & (secs < window[1]) & ~np.isin(rooms, list(exclude_rooms)))[0]
    if n <= 0 or len(pool) == 0:
        return secs, sens, stat
    pick = rng.choice(pool, size=n, replace=True)
    new = secs[pick] + rng.uniform(-60, 60, size=n)
    return (np.concatenate([secs, new]), np.concatenate([sens, sens[pick]]),
            np.concatenate([stat, stat[pick]]))


def _bouts(secs, rooms, gap=300):
    """Maximal runs of consecutive events in one room with gaps under `gap` s: list of (i, j)."""
    out, i = [], 0
    while i < len(secs):
        j = i
        while j + 1 < len(secs) and rooms[j + 1] == rooms[i] and secs[j + 1] - secs[j] < gap:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


# ---------------------------------------------------------------- the families
def morning_onset(secs, lo_h=3, hi_h=12):
    """Seconds after midnight of the first event after the day's longest quiet gap that ends
    between 03:00 and 12:00 (the resident getting up). NaN if there is no such gap."""
    secs = np.sort(np.asarray(secs, float))
    if len(secs) < 2:
        return np.nan
    gap = np.diff(secs); end = secs[1:]
    ok = (end >= lo_h * 3600) & (end < hi_h * 3600)
    if not ok.any():
        return np.nan
    k = np.argmax(np.where(ok, gap, -1))
    return end[k]


def shift_block(day_df, minutes, end_h=12):
    """Delay everything from the morning onset up to 12:00 by `minutes` (v3; v2 used 05:00-12:00)."""
    s = _secs(day_df)
    on = morning_onset(s)
    if np.isnan(on):
        return day_df, False
    s2 = s.copy()
    blk = (s >= on) & (s < end_h * 3600)
    s2[blk] += minutes * 60
    return _rebuild(day_df["ts"].iloc[0].normalize(), s2, day_df["sensor"].values, day_df["state"].values), True


def inject_day(day_df, family, mag, variant, rng, ctx):
    """Return (new_day_df, applied: bool). `mag` is the family's magnitude value, not an index."""
    if len(day_df) < 10:
        return day_df, False
    day0 = day_df["ts"].iloc[0].normalize()
    s = _secs(day_df)
    sens = day_df["sensor"].to_numpy(object)
    stat = day_df["state"].to_numpy(object)
    n0 = len(s)
    rooms = rooms_of(sens)

    if family in ("timing_shift", "drift"):
        return shift_block(day_df, mag)

    if family == "spatial":
        n = max(1, int(round(mag * n0)))
        start = rng.integers(0, max(1, n0 - n))
        blk = np.arange(start, start + n)
        cyc = list(rng.permutation(ctx.rooms))           # each room goes to the next one in a random cycle
        perm = {r: cyc[(k + 1) % len(cyc)] for k, r in enumerate(cyc)}
        sens = sens.copy()
        for i in blk:
            new_room = perm.get(rooms[i], ctx.rooms[0])
            sens[i] = ctx.room_sensor.get(new_room, sens[i])
        return _rebuild(day0, s, sens, stat), True

    if family == "omission":
        idx = np.where(rooms == ctx.target_room)[0]
        if len(idx) < 4:
            return day_df, False
        n = max(1, int(round(mag * len(idx))))
        start = rng.integers(0, len(idx) - n + 1)
        drop = idx[start:start + n]
        keep = np.setdiff1d(np.arange(n0), drop)
        s2, se2, st2 = s[keep], sens[keep], stat[keep]
        if variant == "count_matched":
            s2, se2, st2 = _add_copies(s2, se2, st2, n0 - len(s2), rng, exclude_rooms=[ctx.target_room])
        return _rebuild(day0, s2, se2, st2), True

    if family == "duration":
        bts = [(i, j) for i, j in _bouts(s, rooms)
               if not rooms[i].startswith("Bedroom") and s[j] - s[i] >= 120
               and 6 * 3600 <= s[i] < 22 * 3600 and j > i]
        if not bts:
            return day_df, False
        i, j = bts[rng.integers(0, len(bts))]
        dur = s[j] - s[i]
        extra = mag * 60
        reps = int(np.ceil(extra / dur))
        ins_t, ins_se, ins_st = [], [], []
        for r in range(reps):
            off = s[j] + (r * dur) + (s[i:j + 1] - s[i]) + 1
            ok = off < s[j] + extra
            ins_t.append(off[ok]); ins_se.append(sens[i:j + 1][ok]); ins_st.append(stat[i:j + 1][ok])
        ins_t = np.concatenate(ins_t)
        s2 = s.copy()
        s2[j + 1:] += extra                    # later events happen later
        s2 = np.concatenate([s2, ins_t]); se2 = np.concatenate([sens] + ins_se); st2 = np.concatenate([stat] + ins_st)
        if variant == "count_matched":
            protect = np.concatenate([np.arange(i, j + 1), np.arange(n0, len(s2))])
            s2, se2, st2 = _remove_random(s2, se2, st2, len(s2) - n0, rng, protect=protect)
        return _rebuild(day0, s2, se2, st2), True

    if family == "night":
        L = mag * 60
        day_idx = np.where((s >= 8 * 3600) & (s < 21 * 3600 - L))[0]
        if len(day_idx) < 5:
            return day_df, False
        src0 = s[rng.choice(day_idx)]
        seg = np.where((s >= src0) & (s < src0 + L))[0]
        if len(seg) == 0:
            return day_df, False
        dst0 = rng.uniform(1 * 3600, 4 * 3600)
        new_t = dst0 + (s[seg] - src0)
        s2 = np.concatenate([s, new_t]); se2 = np.concatenate([sens, sens[seg]]); st2 = np.concatenate([stat, stat[seg]])
        if variant == "count_matched":
            protect = np.concatenate([np.where(s < 6 * 3600)[0], np.arange(n0, len(s2))])
            s2, se2, st2 = _remove_random(s2, se2, st2, len(seg), rng, protect=protect)
        return _rebuild(day0, s2, se2, st2), True

    raise ValueError(family)


def inject_split(days, valid_days, family, mag, variant, rng, ctx,
                 prevalence=PREVALENCE, ramp=DRIFT_RAMP_DAYS):
    """Inject one (family, magnitude, variant) into a split.

    days: dict {date -> events DataFrame(ts, sensor, state)}; valid_days: sorted list of dates.
    `mag` is the magnitude value (magnitude(family, mi, scales)). Benchmark use (Phase 3 on): `prevalence`
    of the split's days are injected (drift: one ramp). Returns (new_days, labels: pd.Series by date, 1 = injected).
    """
    labels = pd.Series(0, index=pd.Index(valid_days, name="day"))
    new = dict(days)
    if family == "drift":
        if len(valid_days) < ramp + 2:
            return new, labels
        start = rng.integers(0, len(valid_days) - ramp + 1)
        for k, d in enumerate(valid_days[start:start + ramp]):
            new[d], ok = inject_day(days[d], family, mag * (k + 1) / ramp, variant, rng, ctx)
            labels[d] = int(ok)
        return new, labels
    n = max(1, int(round(prevalence * len(valid_days))))
    order = rng.permutation(len(valid_days))
    done = 0
    for k in order:                      # try days until n injections succeed
        if done >= n:
            break
        d = valid_days[k]
        new[d], ok = inject_day(days[d], family, mag, variant, rng, ctx)
        if ok:
            labels[d] = 1
            done += 1
    return new, labels


# ---------------------------------------------------------------- magnitudes in each home's own units


def _robust_sd(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan
    mad = np.median(np.abs(x - np.median(x))) * 1.4826
    return mad if mad > 0 else np.std(x)


def home_scales(train_days, ctx):
    """Day-to-day spread of the quantities each family changes, from TRAIN days only (minutes)."""
    first, room_min, night_min = [], [], []
    for d, df in train_days.items():
        s = _secs(df)
        first.append(morning_onset(s) / 60)
        rooms = rooms_of(df["sensor"].to_numpy())
        room_min.append(len(np.unique((s[rooms == ctx.target_room] // 60).astype(int))))
        night_min.append(len(np.unique((s[s < 6 * 3600] // 60).astype(int))))
    return {"timing": float(np.clip(_robust_sd(first), *SCALE_CLIP["timing"])),
            "duration": float(np.clip(_robust_sd(room_min), *SCALE_CLIP["duration"])),
            "night": float(np.clip(_robust_sd(night_min), *SCALE_CLIP["night"]))}


def magnitude(family, mi, scales):
    if family in ("omission", "spatial"):
        return SHARE_MAGS[family][mi]                 # already relative to the day
    key = {"timing_shift": "timing", "drift": "timing", "duration": "duration", "night": "night"}[family]
    return MULT[mi] * scales[key]
