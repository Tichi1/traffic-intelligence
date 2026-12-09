"""Quick recheck of a few cameras whose feed IDs MDOT seemed to have
reassigned (Sandy Point, Kent Narrows, OC Drawbridge all had more than one
feed_id show up across different scrapes of the CHART camera list).
"""
import requests

from feeds import candidate_cameras

NAMES = {
    "US 50 AT SANDY POINT EAST",
    "US 50 AT SANDY POINT WEST",
    "US 50 AT KENT NARROWS BRIDGE (new)",
    "US 50 AT OC DRAWBRIDGE (new)",
}

for cam in candidate_cameras():
    if cam["name"] not in NAMES:
        continue
    for url in cam["urls"]:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {cam['name']} → {url}")
                break
        except requests.RequestException:
            pass
    else:
        print(f"❌ {cam['name']}")
