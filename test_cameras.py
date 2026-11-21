import requests

CAMERAS = [
    ("US 50 AT KENT NARROWS BRIDGE", "37003b8e0098007b00488436cf235d0a"),
    ("US 50 AT MD 8 E OF BAY", "ac0036080098007b00488436cf235d0a"),
    ("US 50 AT MD 2 - Ex 23", "8801f65800f700d700437a45351f0214"),
    ("US 50 E OF US 301/MD 3", "7401e15801f700d700437a45351f0214"),
    ("US 50 AT SANDY POINT", "7901e75800f700d700437a45351f0214"),
    ("US 50 AT MD 731 VIENNA TWR", "0901227b0096007b00488436cf235d0a"),
    ("US 50 E. OF RUTLAND RD", "2a0155be026200e50051fa36c4235c0a"),
    ("US 50 AT LOTTSFORD VISTA RD", "d2ff0e21009700e9004ae33696235daa"),
    ("US 50 E. OF SEVERN RIV", "7401e25800f700d700437a45351f0214"),
    ("US 50 AT MD 404 WYE MILLS TWR", "2f0013b20094007b00488436cf235d0a"),
    ("US 50 AT I-97", "8301f15800f700d700437a45351f0214"),
    ("US 50 AT MD 611", "a6004fe80099007b00488436cf235d0a"),
    ("US 50 AT US 301/MD 3", "6f01dc5801f700d700437a45351f0214"),
    ("US 50 AT SIXTY FOOT RD", "8200ccfe00b400300057fa36c4235c0a"),
    ("US 50 AT US 13 SALISBURY BYPASS", "d7000a1f00200031004a8436cf235d0a"),
    ("US 50 E. OF I-95/495", "3801a55801f700d700437a45351f0214"),
    ("US 50 AT Ex 24 MD 70 Rowe Blvd", "fa0017fb008d004b004af03676235daa"),
    ("US 50 AT MD 213", "c1001a40029d00fa0051fa36c4235c0a"),
    ("US 50 AT Ex. 27 MD 2", "6f01dd5800f700d700437a45351f0214"),
    ("US 50 AT US 301 SPLIT", "cb000f1800330014004a8436cf235d0a"),
    ("US 50 AT MD 331", "6d0027da0096007b00488436cf235d0a"),
    ("US 50 E OF ST MARGARETS", "7e01ec5800f700d700437a45351f0214"),
    ("US 50 AT RACETRACK RD", "3200db9600fb00f30056fa36c4235c0a"),
    ("US 50 AT MD 322 EASTON TWR", "050018820095007b00488436cf235d0a"),
    ("US 50 AT US 113", "a00040f20098007b00488436cf235d0a"),
    ("US 50 AT EX 16 DAVIDSONVILLE RD", "000109f6004b00a6004af03676235daa"),
    ("US 50 AT OC DRAWBRIDGE", "3aff0a92008500bb004b8436cf235d0a"),
    ("US 50 E OF MD 565 TRAPPE TWR", "97001d0e0096007b00488436cf235d0a"),
    ("US 50 AT CHURCH RD", "ac016133026300e50051fa36c4235c0a"),
    ("US 50 AT MD 410", "5eff09b3009600e9004ae33696235daa"),
    ("US 50 W OF SALISBURY", "2700e18300fd00f30056fa36c4235c0a"),
    ("US 50 W OF US 301 SPLIT", "40000a9300320014004a8436cf235d0a"),
    ("US 50 AT BLOOMINGDALE RD", "e900fc1700fe00040057fa36c4235c0a"),
    ("US 50 AT MD 202", "6001cd5801f700d700437a45351f0214"),
    ("US 50 E AT MD 90", "58004a9f0099007b00488436cf235d0a"),
    ("US 50 AT SANDY POINT EAST", "490171da00d7006f0062d336c4235c0a"),
    ("US 50 AT SANDY POINT WEST", "3200f6fe0080000b005dd336c4235c0a"),
    ("US 50 AT KENT NARROWS BRIDGE (new)", "bb008726001e0030006ad336c4235c0a"),
    ("US 50 AT OC DRAWBRIDGE (new)", "da00a4ca005e004e006ad336c4235c0a"),
]

SERVERS = [
    "https://strmr3.sha.maryland.gov/rtplive/{}/playlist.m3u8",
    "https://strmr5.sha.maryland.gov/rtplive/{}/playlist.m3u8",
]

working = []
failed = []

print("Testing all cameras on both servers...\n")

for name, feed_id in CAMERAS:
    found = False
    for server in SERVERS:
        url = server.format(feed_id)
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {name} → {url}")
                working.append((name, feed_id, url))
                found = True
                break
        except:
            pass
    if not found:
        print(f"❌ {name}")
        failed.append(name)

print(f"\n✅ Working: {len(working)}")
print(f"❌ Failed: {len(failed)}")