import requests

CAMERAS = [
    ("US 50 AT SANDY POINT EAST", "490171da00d7006f0062d336c4235c0a"),
    ("US 50 AT SANDY POINT WEST", "3200f6fe0080000b005dd336c4235c0a"),
    ("US 50 AT KENT NARROWS BRIDGE", "bb008726001e0030006ad336c4235c0a"),
    ("US 50 AT OC DRAWBRIDGE", "da00a4ca005e004e006ad336c4235c0a"),
]

SERVERS = [
    "https://strmr3.sha.maryland.gov/rtplive/{}/playlist.m3u8",
    "https://strmr5.sha.maryland.gov/rtplive/{}/playlist.m3u8",
]

for name, feed_id in CAMERAS:
    for server in SERVERS:
        url = server.format(feed_id)
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {name} → {url}")
                break
        except:
            pass
    else:
        print(f"❌ {name}")