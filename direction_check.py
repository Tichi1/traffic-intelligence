"""
direction_check.py  —  detect turned cameras using OCR on the direction text and scene comparison

2 independent checks:
    - OCR on the direction text(bottom left corn)
    - Histogram activity vs a reference photo(fallback when ocr fails)

Decision logic:
  - OCR reads wrong direction              → TURNED (definitive)
  - OCR reads correct direction            → normal
  - OCR fails + scene looks different      → TURNED
  - OCR fails + scene looks normal         → normal (fail safe)
  
Reference photos live in view_check/ — one day + one night per camera.
They were captured Nov 14 when cameras were confirmed pointing normally.

Usage (standalone test):
    python3 direction_check.py path/to/photo.jpg "West"
"""

import os
import sys
import re
import cv2
import numpy as np
import glob

try:
    import pytesseract
    TESSERACT_OK = True
except ImportError:
    TESSERACT_OK = False


# constants:
REFERENCE_DIR = 'view_check'

# Map of camera name  →  normal direction text as it appears on the photo.
NORMAL_DIRECTION = {
    "US 50 AT KENT NARROWS BRIDGE":  "west",
    "US 50 AT SANDY POINT WEST":     "west",   # OCR unreadable → scene-only
    "US 50 AT SANDY POINT EAST":     "east",   # OCR unreadable → scene-only
    "US 50 AT MD 202":               "north",  # reads "NNE"
    "US 50 AT I-97":                 "east",   # reads "East"
    "US 50 AT US 301 SPLIT":         "south",  # OCR unreliable → scene helps
    "US 50 AT MD 331":               "south",  # reads "SSE"
    "US 50 AT OC DRAWBRIDGE":        "east",   # reads "ENE"
}

# Compass abbreviation → canonical compass word
ABBREV = {
    "n": "north", "s": "south", "e": "east", "w": "west",
    "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest",
    "nne": "north", "nnw": "north", "sse": "south", "ssw": "south",
    "ene": "east",  "ese": "east",  "wnw": "west",  "wsw": "west",
}

# Similarity threshold: below this → scene is too different → TURNED
# 0.0 = totally different, 1.0 = identical. 0.5 is a safe cutoff.
SIMILARITY_THRESHOLD = 0.15


# reference image cache


# Loaded once at import time: { "US 50 AT KENT NARROWS BRIDGE": {"day": img, "night": img} }
_REFS: dict= {}


def _safe_name(camera_name: str) -> str:
    """Convert camera name to the filename prefix used in view_check/."""
    return camera_name.replace(" ", "_").replace("/", "-").replace(".", "")


def _load_refs():
    """Load all reference images from view_check/ into memory."""
    global _REFS
    if _REFS:
        return  # already loaded

    # Daytime hour cutoff: photos before 18:00 = day, after = night
    # view_check filenames: US_50_AT_KENT_NARROWS_BRIDGE_20261114_130724.jpg
    for cam in NORMAL_DIRECTION:
        prefix = _safe_name(cam)
        pattern = os.path.join(REFERENCE_DIR, f"{prefix}_*.jpg")
        files = sorted(glob.glob(pattern))
        entry = {}
        for f in files:
            # Extract hour from filename: last part before .jpg is HHMMSS
            parts = os.path.basename(f)[:-4].split("_")
            hour = int(parts[-1][:2])  # first 2 digits of HHMMSS
            key = "day" if 6 <= hour < 18 else "night"
            entry[key] = cv2.imread(f)
        if entry:
            _REFS[cam] = entry

_load_refs()

# OCR CHECK

def read_direction_text(img_bgr):
    """
    Read the direction text from the bottom-left corner of a CHART camera photo.
    Tries multiple brightness thresholds so it works in both day and night photos.
    Returns the raw string found (e.g. 'ESE', 'West', 'WNW') or '' if nothing found.
    """
    if not TESSERACT_OK:
        return ""

    h, w = img_bgr.shape[:2]

    # Crop: bottom 12% of height, left 20% of width — that's where the text lives
    patch = img_bgr[int(h * 0.88):h, 0:int(w * 0.20)]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    cfg = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

    # Try thresholds from bright to dim, stop as soon as we get a result.
    # 180 works for daytime (bright white text).
    # 140 / 100 helps night photos where the text is dimmer.
    for thresh in [180, 140, 100]:
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        # Scale up 4x — tesseract reads larger images much more accurately
        big = cv2.resize(mask, (mask.shape[1] * 4, mask.shape[0] * 4),
                         interpolation=cv2.INTER_NEAREST)
        raw = pytesseract.image_to_string(big, config=cfg).strip()
        if raw:
            return raw

    return ""


def canonicalize(text: str) -> str:
    """'ESE' → 'east',  'WNW' → 'west',  'West' → 'west'."""
    t = re.sub(r"[^a-z]", "", text.strip().lower())
    if not t:
        return ""
    if t in ABBREV:
        return ABBREV[t]
    for word in ["north", "south", "east", "west"]:
        if t.startswith(word):
            return word
    return ABBREV.get(t[0], "")


# SCENE SIMILARITY CHECK

def _histogram(img_bgr) -> list:
    """Compute a normalised HSV histogram for the image (ignores very dark pixels)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Mask out near-black pixels (they're just the night sky / shadows, not scene)
    mask = cv2.inRange(hsv, (0, 0, 30), (180, 255, 255))
    hist = cv2.calcHist([hsv], [0, 1], mask, [36, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist

def scene_similarity(img_bgr, camera_name: str, is_night: bool) -> float:
    """
    Compare img_bgr to the reference photo for this camera + time of day.
    Returns a score 0.0 (totally different) → 1.0 (identical).
    Returns 1.0 (assume normal) if no reference is available.
    """
    refs = _REFS.get(camera_name, {})
    ref_key = "night" if is_night else "day"
    ref_img = refs.get(ref_key)

    if ref_img is None:
        return 1.0  # no reference → can't judge → assume normal

    h_new = _histogram(img_bgr)
    h_ref = _histogram(ref_img)
    score = cv2.compareHist(h_new, h_ref, cv2.HISTCMP_CORREL)
    return float(score)



def is_camera_turned(img_bgr, camera_name, normal_direction=None):
    """
    Returns (turned: bool, raw_text: str, canonical: str)

    turned=True  → camera is pointing the wrong way → skip this count
    turned=False → camera looks normal → count as usual

    If OCR can't read anything → returns False (fail safe: don't skip on doubt).
    """
    raw = read_direction_text(img_bgr)
    canon = canonicalize(raw)

    if normal_direction is None:
        normal_direction = NORMAL_DIRECTION.get(camera_name, "")
    normal_direction = normal_direction.lower()

    if not raw or not canon:
        # Can't read text — assume normal (fail safe)
        return False, raw, canon

    turned = (canon != normal_direction)
    return turned, raw, canon

# MAIN CHECK

def is_camera_turned(img_bgr, camera_name: str,
                     is_night: bool = False,
                     normal_direction: str = None) -> tuple:
    """
    Returns (turned: bool, reason: str)

    turned=True  → camera is pointing wrong → skip this count
    turned=False → camera looks normal → count as usual

    Reason is a short string explaining the decision, useful for logging.
    """
    if normal_direction is None:
        normal_direction = NORMAL_DIRECTION.get(camera_name, "")
    normal_direction = normal_direction.lower()

    # Check 1: OCR
    raw = read_direction_text(img_bgr)
    canon = canonicalize(raw)

    if raw and canon:
        if canon != normal_direction:
            return True, f"OCR={raw} expected={normal_direction}"
        else:
            return False, f"OCR={raw} ok"

    # OCR failed — fall back to scene similarity
    sim = scene_similarity(img_bgr, camera_name, is_night)
    if sim < SIMILARITY_THRESHOLD:
        return True, f"OCR=unreadable scene_sim={sim:.2f}<{SIMILARITY_THRESHOLD}"
    else:
        return False, f"OCR=unreadable scene_sim={sim:.2f} ok"




# standalone test 

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 direction_check.py photo.jpg [expected_direction] [day|night]")
        sys.exit(1)

    path = sys.argv[1]
    expected = sys.argv[2] if len(sys.argv) > 2 else None
    is_night = (sys.argv[3].lower() == "night") if len(sys.argv) > 3 else False

    img = cv2.imread(path)
    if img is None:
        print(f"Cannot read {path}")
        sys.exit(1)

    # Guess camera name from filename
    base = os.path.basename(path)
    cam_guess = None
    for cam in NORMAL_DIRECTION:
        if _safe_name(cam) in base:
            cam_guess = cam
            break

    print(f"Camera       : {cam_guess or 'unknown'}")
    print(f"Time of day  : {'night' if is_night else 'day'}")

    raw = read_direction_text(img)
    canon = canonicalize(raw)
    print(f"Raw OCR text : '{raw}'")
    print(f"Canonical    : '{canon}'")

    if cam_guess:
        sim = scene_similarity(img, cam_guess, is_night)
        print(f"Scene sim    : {sim:.3f}  (threshold {SIMILARITY_THRESHOLD})")

    if expected and cam_guess:
        turned, reason = is_camera_turned(img, cam_guess, is_night, expected)
        status = "⚠️  TURNED" if turned else "✅ normal"
        print(f"Decision     : {status}  ({reason})")

    # Save the text patch for inspection
    h, w = img.shape[:2]
    patch = img[int(h * 0.88):h, 0:int(w * 0.20)]
    out = path.replace(".jpg", "_text_patch.jpg")
    cv2.imwrite(out, patch)
    print(f"Patch saved  : {out}")