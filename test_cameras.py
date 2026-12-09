"""Audit script: tests every candidate camera on both stream servers
(strmr3 and strmr5 -- MDOT doesn't publish which feed lives on which) and
reports which ones actually respond.
"""
import requests

from feeds import candidate_cameras

working = []
failed = []

print("Testing all cameras on both servers...\n")

for cam in candidate_cameras():
    found = False
    for url in cam["urls"]:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {cam['name']} → {url}")
                working.append((cam["name"], cam["feed_id"], url))
                found = True
                break
        except requests.RequestException:
            pass
    if not found:
        print(f"❌ {cam['name']}")
        failed.append(cam["name"])

print(f"\n✅ Working: {len(working)}")
print(f"❌ Failed: {len(failed)}")
