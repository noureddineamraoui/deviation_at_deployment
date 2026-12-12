"""
Deviation injection engine for the "Deviation at Deployment" benchmark (Phase 2).

Works on one home's raw events, one calendar day at a time. Six families, three
magnitudes each, and two variants:

  raw            the deviation as it would happen (daily event count may change)
  count_matched  the same deviation, plus compensating removals or additions of
                 events elsewhere on the same day, so the day's total count is
                 unchanged. This removes the "is there extra activity?" shortcut.

Families (magnitude 0 = small, 1 = medium, 2 = large):
  timing_shift   morning block (05:00-12:00) delayed by 30 / 60 / 120 min
  duration       one daytime bout in a non-bedroom room lengthened by 20 / 45 / 90 min
  omission       a contiguous share of the target room's events removed: 1/3, 2/3, all
  night          a daytime episode copied into 01:00-04:00: 10 / 20 / 40 min long
  spatial        a contiguous block of 10 / 20 / 40 % of the day's events moved to
                 other rooms (rooms permuted)
  drift          gradual: the morning block delayed by up to 30 / 60 / 120 min,
                 rising linearly over a 14-day ramp (every ramp day is labelled)

timing_shift, spatial and drift keep the count by construction, so their two
variants are identical. All magnitudes are first picks for the pilot.
"""
import re

import numpy as np
import pandas as pd

FAMILIES = ["timing_shift", "duration", "omission", "night", "spatial", "drift"]
MAGS = {
    "timing_shift": [30, 60, 120],      # minutes
    "duration": [20, 45, 90],           # minutes added
    "omission": [1 / 3, 2 / 3, 1.0],    # share of the target room's events
    "night": [10, 20, 40],              # minutes of night episode
    "spatial": [0.10, 0.20, 0.40],      # share of the day's events relabelled
    "drift": [30, 60, 120],             # final shift in minutes
}
COUNT_PRESERVING = {"timing_shift", "spatial", "drift"}
DRIFT_RAMP_DAYS = 14
PREVALENCE = 0.05

ROOM_WORDS = sorted(["LivingRoom", "DiningRoom", "Bathroom", "Bedroom", "Kitchen", "Hallway", "Hall",
                     "MainEntryway", "Entryway", "Entry", "Office", "Laundry", "Garage", "Workspace",
                     "Closet", "Den", "Study", "Outside", "Lounge", "Dining", "Living", "Toilet"],
                    key=len, reverse=True)
_room_re = re.compile(r"^(%s)([A-Z](?=[A-Z]|$))?" % "|".join(ROOM_WORDS))


def sensor_room(name):
    """Room of a mapped CASAS sensor name: 'KitchenASink' -> 'KitchenA', 'Bedroom' -> 'Bedroom'."""
    m = _room_re.match(str(name))
    if not m:
        return str(name)
    return m.group(1) + (m.group(2) or "")


def rooms_of(sensors):
    """Vectorised sensor_room for an array of sensor names."""
    ser = pd.Series(np.asarray(sensors, object))
    u = ser.unique()
    return ser.map(dict(zip(u, (sensor_room(x) for x in u)))).to_numpy(object)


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


def inject_split(days, valid_days, family, mag_idx, variant, rng, ctx,
                 prevalence=PREVALENCE, ramp=DRIFT_RAMP_DAYS):
    """Inject one (family, magnitude, variant) into a split.

    days: dict {date -> events DataFrame(ts, sensor, state)}; valid_days: sorted list of dates.
    Returns (new_days, labels: pd.Series indexed by date, 1 = injected).
    """
    mag = MAGS[family][mag_idx]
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


# ---------------------------------------------------------------- v2: magnitudes in each home's own units
MULT = [1, 2, 3]          # small, medium, large = 1, 2, 3 x the home's robust day-to-day spread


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
    return {"timing": float(np.clip(_robust_sd(first), 15, 180)),
            "duration": float(np.clip(_robust_sd(room_min), 10, 180)),
            "night": float(np.clip(_robust_sd(night_min), 5, 120))}


def magnitude(family, mi, scales):
    if family in ("omission", "spatial"):
        return MAGS[family][mi]                       # already relative to the day
    key = {"timing_shift": "timing", "drift": "timing", "duration": "duration", "night": "night"}[family]
    return MULT[mi] * scales[key]
