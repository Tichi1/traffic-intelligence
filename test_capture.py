import cv2
from cameras import CAMERAS

def sharpness(frame):
    # Higher = sharper (measures how much edge detail the image has)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def capture_first(url):
    # The OLD way: take the very first frame
    cap = cv2.VideoCapture(url)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

def capture_sharpest(url, warmup=30, candidates=5, gap=5):
    # The NEW way: let the stream warm up, then keep the sharpest of several frames
    cap = cv2.VideoCapture(url)
    best, best_score, last = None, -1, None
    for i in range(warmup + candidates * gap):
        ret, frame = cap.read()
        if not ret:
            break
        last = frame
        if i >= warmup and (i - warmup) % gap == 0:
            s = sharpness(frame)
            if s > best_score:
                best, best_score = frame, s
    cap.release()
    return best if best is not None else last

    
if __name__ == "__main__":
    for cam in CAMERAS:
        old = capture_first(cam["stream_url"])
        new = capture_sharpest(cam["stream_url"])
        if old is None or new is None:
            print(f"❌ {cam['name']}")
            continue
        name = cam["name"].replace(" ", "_").replace(".", "").replace("/", "-")
        # Save side by side: old on the left, new on the right
        cv2.imwrite(f"test_{name}.jpg", cv2.hconcat([old, new]))
        print(f"{cam['name']:35} sharpness old: {sharpness(old):7.0f}   new: {sharpness(new):7.0f}")
