import re
import requests

CANDIDATES = [
    # (zone, name, url)
    ("DC Side", "US 50 AT MD 410", "https://strmr5.sha.maryland.gov/rtplive/5eff09b3009600e9004ae33696235daa/playlist.m3u8"),
    ("DC Side", "US 50 AT LOTTSFORD VISTA RD", "https://strmr5.sha.maryland.gov/rtplive/d2ff0e21009700e9004ae33696235daa/playlist.m3u8"),
    ("DC Side", "US 50 AT CHURCH RD", "https://strmr3.sha.maryland.gov/rtplive/ac016133026300e50051fa36c4235c0a/playlist.m3u8"),
    ("DC Side", "US 50 E OF US 301/MD 3", "https://strmr3.sha.maryland.gov/rtplive/7401e15801f700d700437a45351f0214/playlist.m3u8"),
    ("DC Side", "US 50 AT EX 16 DAVIDSONVILLE RD", "https://strmr5.sha.maryland.gov/rtplive/000109f6004b00a6004af03676235daa/playlist.m3u8"),
    ("Bay Bridge", "US 50 E. OF RUTLAND RD", "https://strmr3.sha.maryland.gov/rtplive/2a0155be026200e50051fa36c4235c0a/playlist.m3u8"),
    ("Bay Bridge", "US 50 AT MD 2 - Ex 23", "https://strmr5.sha.maryland.gov/rtplive/8801f65800f700d700437a45351f0214/playlist.m3u8"),
    ("Bay Bridge", "US 50 AT Ex 24 MD 70 Rowe Blvd", "https://strmr5.sha.maryland.gov/rtplive/fa0017fb008d004b004af03676235daa/playlist.m3u8"),
    ("Bay Bridge", "US 50 AT Ex. 27 MD 2", "https://strmr5.sha.maryland.gov/rtplive/6f01dd5800f700d700437a45351f0214/playlist.m3u8"),
    ("Bay Bridge", "US 50 AT SANDY POINT WEST", "https://strmr5.sha.maryland.gov/rtplive/3200f6fe0080000b005dd336c4235c0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT KENT NARROWS (other)", "https://strmr3.sha.maryland.gov/rtplive/37003b8e0098007b00488436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 W OF US 301 SPLIT", "https://strmr3.sha.maryland.gov/rtplive/40000a9300320014004a8436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT US 301 SPLIT", "https://strmr3.sha.maryland.gov/rtplive/cb000f1800330014004a8436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT BLOOMINGDALE RD", "https://strmr3.sha.maryland.gov/rtplive/e900fc1700fe00040057fa36c4235c0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT MD 213", "https://strmr3.sha.maryland.gov/rtplive/c1001a40029d00fa0051fa36c4235c0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT MD 331", "https://strmr5.sha.maryland.gov/rtplive/6d0027da0096007b00488436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 E OF MD 565 TRAPPE TWR", "https://strmr3.sha.maryland.gov/rtplive/97001d0e0096007b00488436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT MD 731 VIENNA TWR", "https://strmr5.sha.maryland.gov/rtplive/0901227b0096007b00488436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 W OF SALISBURY", "https://strmr3.sha.maryland.gov/rtplive/2700e18300fd00f30056fa36c4235c0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 E AT MD 90", "https://strmr3.sha.maryland.gov/rtplive/58004a9f0099007b00488436cf235d0a/playlist.m3u8"),
    ("Eastern Shore", "US 50 AT MD 611", "https://strmr5.sha.maryland.gov/rtplive/a6004fe80099007b00488436cf235d0a/playlist.m3u8"),
]

print(f"{'Zone':14} {'Camera':33} {'Resolution':>11} {'Bitrate':>10}")
print("-" * 72)
for zone, name, url in CANDIDATES:
    try:
        text = requests.get(url, timeout=5).text
        res = re.search(r"RESOLUTION=(\d+x\d+)", text)
        bw = re.search(r"BANDWIDTH=(\d+)", text)
        res = res.group(1) if res else "?"
        bw = f"{int(bw.group(1)) // 1000} kbps" if bw else "?"
        print(f"{zone:14} {name:33} {res:>11} {bw:>10}")
    except Exception:
        print(f"{zone:14} {name:33} {'error':>11}")