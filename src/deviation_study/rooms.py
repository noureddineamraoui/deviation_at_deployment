"""Room of a sensor in the mapped-name CASAS release ('KitchenASink' -> 'KitchenA', 'Bedroom' -> 'Bedroom').

In the older homes (hh, kyoto, shib, aruba, milan) one name already covers several sensors of a room;
the room is then the name itself.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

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
