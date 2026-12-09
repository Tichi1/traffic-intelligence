"""Loads camera feed definitions from camera_feeds.json (gitignored, not in this repo).

See camera_feeds.example.json for the expected structure. To run anything
that touches live cameras, copy that file to camera_feeds.json and fill in
real feed IDs from MDOT's CHART system (chart.maryland.gov).
"""
import json
import os

_PATH = os.path.join(os.path.dirname(__file__), "camera_feeds.json")


def _load():
    if not os.path.exists(_PATH):
        raise FileNotFoundError(
            f"{_PATH} not found. Copy camera_feeds.example.json to "
            "camera_feeds.json and fill in real feed IDs to run this."
        )
    with open(_PATH) as f:
        return json.load(f)


def stream_url(server, feed_id):
    return f"https://{server}.sha.maryland.gov/rtplive/{feed_id}/playlist.m3u8"


def production_cameras():
    """The 7 cameras the pipeline actually runs on."""
    data = _load()
    out = []
    for cam in data["production"]:
        out.append({
            "name": cam["name"],
            "location": cam["location"],
            "feed_id": cam["feed_id"],
            "stream_url": stream_url(cam["server"], cam["feed_id"]),
            "tier": cam.get("tier", "high"),
        })
    return out


SERVERS = ["strmr3", "strmr5"]


def candidate_cameras():
    """The ~40 MDOT cameras along the corridor that were scouted before
    narrowing down to the 7 in production (see audit scripts). Some entries
    don't record which of the two stream servers (strmr3/strmr5) they're on
    -- that's genuine, the audit scripts figured it out by trying both."""
    data = _load()
    out = []
    for name, cam in data["candidates"].items():
        servers = [cam["server"]] if cam.get("server") else SERVERS
        urls = [stream_url(s, cam["feed_id"]) for s in servers]
        out.append({"zone": cam.get("zone"), "name": name, "feed_id": cam["feed_id"], "urls": urls})
    return out
