import cv2
import pyttsx3
import math
import time
import subprocess
import sys
import threading
import queue
import numpy as np
from collections import deque
from ultralytics import YOLOWorld

# ─────────────────────────────────────────────────────────────────────────────
# 1.  SPEECH ENGINE
#     We use subprocess to call espeak/say directly — this completely bypasses
#     pyttsx3's runAndWait() hang bug and works reliably on every call.
#     Falls back to pyttsx3 if espeak is unavailable.
# ─────────────────────────────────────────────────────────────────────────────
import platform

def _detect_tts():
    """Return 'espeak', 'say' (macOS), or 'pyttsx3'."""
    if platform.system() == "Darwin":
        return "say"
    try:
        subprocess.run(["espeak", "--version"],
                       capture_output=True, check=True)
        return "espeak"
    except Exception:
        return "pyttsx3"

TTS_BACKEND = _detect_tts()
print(f"[TTS] Using backend: {TTS_BACKEND}")

# --- pyttsx3 fallback (re-initialised each call to avoid hang) ---------------
def _speak_pyttsx3(text: str):
    try:
        eng = pyttsx3.init()
        eng.setProperty("rate", 150)
        eng.say(text)
        eng.runAndWait()
        eng.stop()
    except Exception as e:
        print(f"[TTS ERROR] pyttsx3: {e}")

def speak_blocking(text: str):
    """Speak text synchronously. Called from the speaker thread only."""
    try:
        if TTS_BACKEND == "espeak":
            subprocess.run(["espeak", "-s", "150", "-v", "en", text],
                           capture_output=True)
        elif TTS_BACKEND == "say":
            subprocess.run(["say", "-r", "170", text],
                           capture_output=True)
        else:
            _speak_pyttsx3(text)
    except Exception as e:
        print(f"[TTS ERROR] {e}")
        _speak_pyttsx3(text)   # last resort

# --- Dedicated speaker thread ------------------------------------------------
speech_queue: queue.Queue[str | None] = queue.Queue()

def speaker_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        print(f"[SPEAK] {text}")
        speak_blocking(text)
        speech_queue.task_done()

threading.Thread(target=speaker_worker, daemon=True).start()

# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL
# ─────────────────────────────────────────────────────────────────────────────
model = YOLOWorld("yolov8s-world.pt")

BASE_OBJECTS = [
    # Electronics
    "monitor", "laptop", "desktop computer", "keyboard", "mouse",
    "phone", "smartphone", "tablet", "headphones", "earphones",
    "charger", "USB charger", "power adapter", "cable", "remote control",
    # Furniture
    "chair", "desk", "table",
    # Stationery
    "pen", "pencil", "notebook", "book", "textbook", "paper", "folder","Id card"
    # Bags
    "bag", "backpack", "handbag",
    # Drinks / food
    "bottle", "water bottle", "drinking bottle", "cup", "mug",
    # Clothing / accessories
    "shoes", "sneakers", "glasses", "spectacles", "watch", "wallet",
    # Nature / animals
    "tree", "plant", "flower", "dog", "cat",
    # Vehicles
    "car", "bicycle",
]

# De-duplicate
seen_s: set = set()
CLASSES: list = []
for o in BASE_OBJECTS:
    if o not in seen_s:
        seen_s.add(o)
        CLASSES.append(o)

model.set_classes(CLASSES)
print(f"[MODEL] {len(CLASSES)} classes loaded")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  COLOUR HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def ambient_brightness(hsv: np.ndarray) -> float:
    return float(np.median(hsv[:, :, 2]))

def dominant_color(roi_hsv: np.ndarray, amb: float) -> str:
    if roi_hsv.size == 0:
        return "unknown"
    h = float(np.median(roi_hsv[:, :, 0]))
    s = float(np.median(roi_hsv[:, :, 1]))
    v = float(np.median(roi_hsv[:, :, 2]))
    if v < max(30, amb * 0.30):            return "black"
    if v > min(220, amb * 1.10) and s < 40: return "white"
    if s < 40:                             return "grey" if v < 180 else "silver"
    if h < 10 or h >= 160:                 return "red"
    if h < 25:                             return "orange"
    if h < 35:                             return "yellow"
    if h < 85:                             return "green"
    if h < 100:                            return "cyan"
    if h < 130:                            return "blue"
    if h < 150:                            return "purple"
    return "pink"

# ─────────────────────────────────────────────────────────────────────────────
# 4.  DIRECTION
# ─────────────────────────────────────────────────────────────────────────────
def direction(bx, by, fw, fh) -> str:
    col = "left" if bx < fw*0.38 else ("right" if bx > fw*0.62 else "")
    row = "top"  if by < fh*0.38 else ("bottom" if by > fh*0.62 else "")
    parts = [row, col]
    desc  = " ".join(p for p in parts if p)
    return f"at the {desc}" if desc else "in the center"

# ─────────────────────────────────────────────────────────────────────────────
# 5.  CAMERA
# ─────────────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cv2.namedWindow("ColourEcho", cv2.WINDOW_NORMAL)
cv2.resizeWindow("ColourEcho", 960, 680)

FW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
FH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
CX, CY = FW / 2, FH / 2

# ─────────────────────────────────────────────────────────────────────────────
# 6.  TUNING
# ─────────────────────────────────────────────────────────────────────────────
CONF          = 0.15   # detection confidence threshold
IOU           = 0.40   # NMS threshold
STAB_WIN      = 5      # stability window (frames)
STAB_NEED     = 3      # min hits in window to be "stable"
COOLDOWN      = 6.0    # seconds before same label is re-announced

# ─────────────────────────────────────────────────────────────────────────────
# 7.  STATE
# ─────────────────────────────────────────────────────────────────────────────
stab:    dict[str, deque] = {}   # label → rolling bool deque
queued:  dict[str, float] = {}   # label → last queued timestamp

COLORS = [(0,220,0),(0,180,255),(255,120,0),(180,0,255),(0,255,200),(255,60,120)]

# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

print("[ColourEcho] Running — press Q to quit")

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    amb = ambient_brightness(hsv)

    results = model.predict(frame, conf=CONF, iou=IOU, verbose=False)

    # ── Build detection list ──────────────────────────────────────────────
    dets = []
    for r in results:
        for box in r.boxes:
            cf = float(box.conf[0])
            if cf < CONF:
                continue
            cid = int(box.cls[0])
            if cid >= len(CLASSES):
                continue
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            bx, by = (x1+x2)/2, (y1+y2)/2
            roi    = hsv[max(0,y1):y2, max(0,x1):x2]
            color  = dominant_color(roi, amb)
            label  = f"{color} {CLASSES[cid]}".strip()
            dist   = math.hypot(CX-bx, CY-by)
            dets.append(dict(label=label, conf=cf, box=(x1,y1,x2,y2),
                             bx=bx, by=by, dist=dist))

    dets.sort(key=lambda d: d["dist"])

    # ── Update stability buffers for every known label ───────────────────
    visible = {d["label"] for d in dets}
    for lbl in set(stab) | visible:
        if lbl not in stab:
            stab[lbl] = deque(maxlen=STAB_WIN)
        stab[lbl].append(lbl in visible)

    # ── Draw ─────────────────────────────────────────────────────────────
    for i, d in enumerate(dets):
        x1,y1,x2,y2 = d["box"]
        c = COLORS[i % len(COLORS)]
        cv2.rectangle(frame, (x1,y1), (x2,y2), c, 2)
        cv2.putText(frame, f"{d['label']} ({d['conf']:.0%})",
                    (x1, max(y1-10,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

    # ── HUD ──────────────────────────────────────────────────────────────
    cv2.circle(frame, (int(CX), int(CY)), 6, (0,0,255), -1)
    cv2.putText(frame,
                f"Amb:{amb:.0f}  Det:{len(dets)}  Q:{speech_queue.qsize()}",
                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
    cv2.imshow("ColourEcho", frame)

    # ── Announce every stable object that isn't on cooldown ──────────────
    # ── Announce every stable object that isn't on cooldown ──────────────
    now = time.time()
    for d in dets:
        lbl = d["label"]

        # stability gate
        if sum(stab.get(lbl, [])) < STAB_NEED:
            continue

        # cooldown gate
        if now - queued.get(lbl, 0.0) < COOLDOWN:
            continue

        # queue cap — never pile up more than 3 pending announcements
        if speech_queue.qsize() >= 3:
            continue

        phrase = f"{lbl}"                 # e.g. "blue bottle"
        speech_queue.put(phrase)
        queued[lbl] = now
        print(f"[QUEUED] {phrase}  (conf={d['conf']:.0%})")

    # ── Prune vanished labels ─────────────────────────────────────────────
    for lbl in list(stab):
        if not any(stab[lbl]):
            del stab[lbl]
            queued.pop(lbl, None)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ─────────────────────────────────────────────────────────────────────────────
# 9.  SHUTDOWN
# ─────────────────────────────────────────────────────────────────────────────
speech_queue.put(None)
cap.release()
cv2.destroyAllWindows()