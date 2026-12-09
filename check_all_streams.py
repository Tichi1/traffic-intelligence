"""Audit script: checks which candidate MDOT cameras along the corridor are
actually live. This is how the 7 production cameras in cameras.py got
picked out of ~40 candidates -- most feeds were dead, low quality, or
pointed somewhere not useful for this corridor.
"""
import requests

from feeds import candidate_cameras

for cam in candidate_cameras():
    for url in cam["urls"]:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {cam['zone']} / {cam['name']} → {url}")
                break
        except requests.RequestException:
            pass
    else:
        print(f"❌ {cam['zone']} / {cam['name']}")
