def url(server, feed_id):
    return f"https://{server}.sha.maryland.gov/rtplive/{feed_id}/playlist.m3u8"

def cam(name, location, server, feed_id, tier="high"):
    return {"name": name, "location": location, "feed_id": feed_id,
            "stream_url": url(server, feed_id), "tier": tier}

CAMERAS = [
    cam("US 50 AT MD 202",              "DC Side",       "strmr5", "6001cd5801f700d700437a45351f0214"),
    cam("US 50 AT I-97",                "Bay Bridge",    "strmr5", "8301f15800f700d700437a45351f0214"),
    cam("US 50 AT SANDY POINT WEST",    "Bay Bridge",    "strmr5", "3200f6fe0080000b005dd336c4235c0a"),
    cam("US 50 AT KENT NARROWS BRIDGE", "Eastern Shore", "strmr3", "37003b8e0098007b00488436cf235d0a"),
    cam("US 50 AT US 301 SPLIT",        "Eastern Shore", "strmr3", "cb000f1800330014004a8436cf235d0a"),
    cam("US 50 AT MD 331",              "Eastern Shore", "strmr5", "6d0027da0096007b00488436cf235d0a"),
    cam("US 50 AT OC DRAWBRIDGE",       "Eastern Shore", "strmr3", "da00a4ca005e004e006ad336c4235c0a", tier="low"),
]