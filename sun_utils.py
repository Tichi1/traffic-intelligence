from datetime import datetime
from zoneinfo import ZoneInfo
from astral import LocationInfo
from astral.sun import sun

TZ = ZoneInfo("America/New_York")

# One central point on Route 50 (near the Bay Bridge).
# Sunrise/sunset differ by only 5 minutes across the whole corridor.
ROUTE_50 = LocationInfo("Route 50", "Maryland", "America/New_York", 38.99, -76.40)

def is_daylight(dt):
    """True if dt (local time) is between sunrise and sunset that day."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)
    s = sun(ROUTE_50.observer, date=dt.date(), tzinfo=TZ)
    return s["sunrise"] <= dt <= s["sunset"]

if __name__ == "__main__":
    now = datetime.now()
    s = sun(ROUTE_50.observer, date=now.date(), tzinfo=TZ)
    print(f"Today sunrise: {s['sunrise'].strftime('%H:%M')}")
    print(f"Today sunset:  {s['sunset'].strftime('%H:%M')}")
    print(f"Is it daylight right now? {is_daylight(now)}")