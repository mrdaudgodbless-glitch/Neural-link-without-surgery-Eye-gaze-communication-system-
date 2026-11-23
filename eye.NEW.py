"""
NEURAL LINK WITHOUT SURGERY
Eye-gaze communication system Prototypefor paralysed patients
GenHacks 2026 - Healthcare track
Built with OpenCV + MediaPipe (Face Landmarker, iris tracking, blink detection)

Run:   python neural_link_eye_gaze.py            (webcam 0)
       python neural_link_eye_gaze.py video.mp4  (test with a video file)
Needs: face_landmarker.task in the same folder
Keys:  C calibrate | M mouse test | F fullscreen | + / - dwell time | Q quit
"""
import os
import sys
import time
import threading
import collections

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ===================================================================== settings
MODEL_PATH = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
SOURCE = "video.mp4"
if len(sys.argv) > 1:
    SOURCE = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]

W, H = 1280, 720
WIN = "Neural Link - Eye Gaze Communication"
DWELL_DEFAULT = 1.2      # seconds of steady gaze to press a key
GRACE = 0.30             # tolerated gaze loss before the timer resets
COOLDOWN = 0.9           # pause after each key press
SMOOTH = 0.22            # gaze smoothing (lower = smoother)
BLINK_ON = 0.50          # blink score treated as "eyes closed"
BLINK_FREEZE = 0.35      # freeze the cursor while blinking
BLINK_HOLD = 1.5         # seconds of closed eyes = emergency alert
MAX_LEN = 120

# ===================================================================== palette (BGR)
BG_TOP, BG_BOT = (44, 30, 22), (22, 14, 10)
PANEL = (64, 46, 34)
PANEL_DARK = (38, 26, 18)
SHADOW = (18, 12, 9)
HOVER = (98, 74, 54)
TEXT = (246, 241, 236)
MUTED = (176, 156, 136)
TEAL = (191, 212, 45)
AMBER = (36, 191, 251)
GREEN = (128, 222, 74)
RED = (113, 113, 248)
BLUE = (250, 165, 96)
VIOLET = (250, 140, 167)
AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_DUPLEX

# ===================================================================== keyboard layout
PHRASES = [("YES", GREEN), ("NO", RED), ("WATER", BLUE), ("HELP", RED),
           ("PAIN", RED), ("FOOD", AMBER), ("MUM", VIOLET), ("DOCTOR", TEAL)]
LETTER_ROWS = ["ABCDEFGHI", "JKLMNOPQR", "STUVWXYZ."]

KEYS = []


def _add(label, kind, rect, accent):
    KEYS.append(dict(label=label, kind=kind, rect=rect, accent=accent))


for i, (lab, col) in enumerate(PHRASES):
    _add(lab, "phrase", (24 + i * 117, 184, 109, 84), col)
for r, row in enumerate(LETTER_ROWS):
    for c, ch in enumerate(row):
        _add(ch, "letter", (24 + c * 104, 284 + r * 86, 96, 78), TEAL)
_x = 24
for lab, kind, wd, col in (("SPACE", "space", 300, TEAL), ("DELETE", "delete", 190, AMBER),
                           ("CLEAR", "clear", 190, MUTED), ("SPEAK", "speak", 224, GREEN)):
    _add(lab, kind, (_x, 542, wd, 84), col)
    _x += wd + 8


# ===================================================================== drawing helpers
def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def make_background():
    col = np.zeros((H, 1, 3), np.uint8)
    for y in range(H):
        col[y, 0] = mix(BG_TOP, BG_BOT, y / H)
    return np.repeat(col, W, axis=1)


BG = make_background()

HOME_IMAGE = "home.jpg"


def load_cover():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), HOME_IMAGE)
    img = cv2.imread(path)
    if img is None:
        print("Image not found - using plain background.")
        return None
    ih, iw = img.shape[:2]
    k = max(W / iw, H / ih)
    img = cv2.resize(img, (int(iw * k) + 1, int(ih * k) + 1), interpolation=cv2.INTER_CUBIC)
    y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y0:y0 + H, x0:x0 + W].astype(np.float32)


_COVER = load_cover()
if _COVER is None:
    HOME_BG = APP_BG = BG.copy()
else:
    _home = _COVER * np.linspace(0.55, 1.0, W, dtype=np.float32)[None, :, None] * 0.95
    HOME_BG = np.clip(_home + np.array(BG_BOT, np.float32) * 0.35, 0, 255).astype(np.uint8)
    _soft = cv2.GaussianBlur(_COVER, (0, 0), 4) * 0.50
    APP_BG = np.clip(_soft + BG.astype(np.float32) * 0.60, 0, 255).astype(np.uint8)


def rrect(img, x, y, w, h, r, color):
    r = min(r, w // 2, h // 2)
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(img, (cx, cy), r, color, -1, AA)


def rrect_outline(img, x, y, w, h, r, color, t=2):
    cv2.line(img, (x + r, y), (x + w - r, y), color, t, AA)
    cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, t, AA)
    cv2.line(img, (x, y + r), (x, y + h - r), color, t, AA)
    cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, t, AA)
    cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, t, AA)
    cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, color, t, AA)
    cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, color, t, AA)
    cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, color, t, AA)


def text_l(img, s, x, y, scale=0.6, color=TEXT, thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, AA)


def text_c(img, s, cx, cy, scale=0.6, color=TEXT, thick=1):
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    cv2.putText(img, s, (int(cx - tw / 2), int(cy + th / 2)), FONT, scale, color, thick, AA)


def text_r(img, s, xr, y, scale=0.6, color=TEXT, thick=1):
    (tw, _), _ = cv2.getTextSize(s, FONT, scale, thick)
    cv2.putText(img, s, (int(xr - tw), int(y)), FONT, scale, color, thick, AA)


def card(img, x, y, w, h, title=None):
    rrect(img, x, y + 3, w, h, 16, SHADOW)
    rrect(img, x, y, w, h, 16, PANEL)
    if title:
        text_l(img, title, x + 16, y + 22, 0.45, MUTED)


# ===================================================================== speech (non-blocking)
_speak_lock = threading.Lock()


def speak(text):
    def run():
        with _speak_lock:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", 150)
                print(f"SPEAKING: {text}")
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print("Speech unavailable:", e)
    threading.Thread(target=run, daemon=True).start()


# ===================================================================== gaze estimation
# (iris centre, image-left corner, image-right corner, upper lid, lower lid)
EYES = [dict(iris=468, a=33, b=133, top=159, bot=145),
        dict(iris=473, a=362, b=263, top=386, bot=374)]


def raw_gaze(lm):
    """Iris position inside the eye socket (head-turn independent), both eyes averaged."""
    xs, ys = [], []
    for e in EYES:
        width = (lm[e["b"]].x - lm[e["a"]].x) or 1e-6
        mid_y = (lm[e["top"]].y + lm[e["bot"]].y) / 2
        xs.append((lm[e["iris"]].x - lm[e["a"]].x) / width)
        ys.append((lm[e["iris"]].y - mid_y) / abs(width))
    return float(np.mean(xs)), float(np.mean(ys))


def get_blink(results):
    try:
        d = {c.category_name: c.score for c in results.face_blendshapes[0]}
        return (d.get("eyeBlinkLeft", 0.0) + d.get("eyeBlinkRight", 0.0)) / 2
    except Exception:
        return 0.0


CAL_POINTS = [(0.1, 0.15), (0.9, 0.15), (0.9, 0.85), (0.1, 0.85), (0.5, 0.5)]
CAL_TIME, CAL_SKIP = 2.6, 1.0
cal = dict(cx=None, cy=None)


def to_screen(rx, ry):
    if cal["cx"] is not None:
        v = np.array([rx, ry, 1.0])
        sx, sy = float(cal["cx"] @ v), float(cal["cy"] @ v)
    else:                                   # rough default until calibrated
        sx = 0.1 + (rx - 0.38) / 0.24 * 0.8
        sy = 0.15 + (ry + 0.07) / 0.14 * 0.7
    return float(np.clip(sx, 0, 1) * W), float(np.clip(sy, 0, 1) * H)


def finish_calibration(data):
    if any(len(d) < 8 for d in data):
        print("Calibration failed: face not seen long enough.")
        return False
    med = [np.median(np.array(d), axis=0) for d in data]
    A = np.array([[m[0], m[1], 1.0] for m in med])
    cx = np.linalg.lstsq(A, np.array([p[0] for p in CAL_POINTS]), rcond=None)[0]
    cy = np.linalg.lstsq(A, np.array([p[1] for p in CAL_POINTS]), rcond=None)[0]
    if cx[0] > 1 and cy[1] > 1:             # sanity: right/down eye movement -> right/down cursor
        cal["cx"], cal["cy"] = cx, cy
        print("Calibration OK")
        return True
    print("Calibration rejected (eye movement too small). Try again.")
    return False


# ===================================================================== UI drawing
def draw_header(c, S, now):
    cv2.rectangle(c, (0, 0), (W, 72), PANEL_DARK, -1)
    cv2.line(c, (0, 72), (W, 72), mix(PANEL_DARK, TEAL, 0.55), 2, AA)
    cv2.circle(c, (40, 36), 17, TEAL, 2, AA)
    cv2.circle(c, (40, 36), 9, TEAL, -1, AA)
    cv2.circle(c, (40, 36), 4, PANEL_DARK, -1, AA)
    text_l(c, "NEURAL LINK WITHOUT SURGERY", 76, 34, 0.85, TEXT, 2)
    text_l(c, "Eye-gaze communication system for paralysed patients   |   GenHacks 2026 - Healthcare track",
           77, 58, 0.45, MUTED)
    if S["mouse_mode"]:
        label, col = "MOUSE TEST", AMBER
    elif S["face_ok"]:
        label, col = "LIVE TRACKING", GREEN
    else:
        label, col = "NO FACE", RED
    rrect(c, 1076, 20, 180, 32, 16, mix(PANEL_DARK, col, 0.22))
    pulse = 4 + int(2 * np.sin(now * 5)) if col == GREEN else 5
    cv2.circle(c, (1098, 36), pulse, col, -1, AA)
    text_l(c, label, 1114, 42, 0.5, col, 1)


def fit_tail(s, scale, thick, maxw):
    t, trimmed = s, False
    while t and cv2.getTextSize(("..." if trimmed else "") + t, FONT, scale, thick)[0][0] > maxw:
        t, trimmed = t[1:], True
    return ("..." if trimmed else "") + t


def draw_message(c, S, now):
    x, y, w, h = 24, 88, 928, 80
    alert = now < S["alert_until"]
    if alert:
        k = 0.55 + 0.3 * np.sin(now * 10)
        rrect(c, x, y, w, h, 18, mix(PANEL, RED, k))
        text_c(c, "EMERGENCY ALERT ACTIVATED", x + w / 2, y + h / 2, 1.1, TEXT, 2)
        return
    card(c, x, y, w, h)
    rrect(c, x, y, 8, h, 4, TEAL)
    text_l(c, "MESSAGE", x + 28, y + 24, 0.45, MUTED)
    text_r(c, f"{len(S['message'])}/{MAX_LEN}", x + w - 18, y + 24, 0.45, MUTED)
    if S["message"]:
        caret = "|" if int(now * 2) % 2 == 0 else ""
        text_l(c, fit_tail(S["message"], 1.0, 2, 860) + caret, x + 28, y + 62, 1.0, TEXT, 2)
    else:
        text_l(c, "Look at a key and hold your gaze to type...", x + 28, y + 62, 0.8, MUTED)


def draw_key(c, i, S, now):
    b = KEYS[i]
    x, y, w, h = b["rect"]
    acc, kind = b["accent"], b["kind"]
    active = (S["hover"] == i)
    p = min(S["progress"], 1.0) if active else 0.0

    base = PANEL
    if b["label"] in ("HELP", "PAIN"):
        base = mix(PANEL, RED, 0.16)
    elif kind == "speak":
        base = mix(PANEL, GREEN, 0.28)
    if active:
        base = mix(base, mix(HOVER, acc, 0.45), 0.35 + 0.65 * p)

    rrect(c, x, y + 3, w, h, 14, SHADOW)
    rrect(c, x, y, w, h, 14, base)
    cv2.line(c, (x + 14, y + 1), (x + w - 14, y + 1), mix(base, TEXT, 0.12), 1, AA)

    if kind == "letter":
        text_c(c, b["label"], x + w / 2, y + h / 2 - 4, 1.0, TEXT, 2)
    elif kind == "phrase":
        text_c(c, b["label"], x + w / 2, y + h / 2 - 8, 0.62, TEXT, 2)
    else:
        text_c(c, b["label"], x + w / 2, y + h / 2 - 4, 0.8, TEXT, 2)

    bar_y, bar_w = y + h - 14, w - 28
    if active:
        rrect_outline(c, x, y, w, h, 14, acc, 3)
        rrect(c, x + 14, bar_y, bar_w, 5, 2, mix(base, (0, 0, 0), 0.4))
        if p > 0.03:
            rrect(c, x + 14, bar_y, max(6, int(bar_w * p)), 5, 2, acc)
    elif kind == "phrase":
        rrect(c, x + w // 2 - 14, bar_y, 28, 4, 2, acc)

    fl = S["flash"]
    if fl and fl[0] == i:
        a = 1 - (now - fl[1]) / 0.5
        if a > 0:
            rrect_outline(c, x - 3, y - 3, w + 6, h + 6, 16, mix(base, TEXT, a), 4)


def draw_side(c, S, now):
    x, w = 976, 280
    # --- camera card
    card(c, x, 88, w, 184, "EYE TRACKER")
    if S["preview"] is not None:
        c[116:264, x + 8:x + 8 + 264] = S["preview"]
    else:
        rrect(c, x + 8, 116, 264, 148, 8, PANEL_DARK)
    rrect_outline(c, x + 8, 116, 264, 148, 8, mix(PANEL, TEAL, 0.5), 1)
    # --- status card
    y = 284
    card(c, x, y, w, 170, "SYSTEM STATUS")
    rows = [("Tracking", "FACE LOCKED" if S["face_ok"] else "NO FACE", GREEN if S["face_ok"] else RED),
            ("Input", "MOUSE TEST" if S["mouse_mode"] else "EYE GAZE", AMBER if S["mouse_mode"] else TEAL),
            ("Calibration", "DONE" if cal["cx"] is not None else "DEFAULT [C]",
             GREEN if cal["cx"] is not None else AMBER),
            ("Dwell time", f"{S['dwell']:.1f} s", TEXT),
            ("Blink", "", TEXT),
            ("Speed", f"{S['fps']:.0f} FPS", TEXT)]
    for k, (lab, val, col) in enumerate(rows):
        yy = y + 52 + k * 22
        text_l(c, lab, x + 16, yy, 0.5, MUTED)
        if lab == "Blink":
            bx = x + w - 16 - 110
            rrect(c, bx, yy - 9, 110, 8, 4, PANEL_DARK)
            fill = int(110 * min(1.0, S["blink"]))
            if fill > 4:
                rrect(c, bx, yy - 9, fill, 8, 4, AMBER if S["blink"] > BLINK_ON else TEAL)
        else:
            text_r(c, val, x + w - 16, yy, 0.5, col)
    # --- emergency card
    y = 464
    card(c, x, y, w, 88, "EMERGENCY BLINK")
    text_l(c, f"Close both eyes for {BLINK_HOLD:.1f} s", x + 16, y + 46, 0.5, TEXT)
    rrect(c, x + 16, y + 62, w - 32, 10, 5, PANEL_DARK)
    pr = min(1.0, S["blink_hold"] / BLINK_HOLD)
    if pr > 0.02:
        rrect(c, x + 16, y + 62, max(8, int((w - 32) * pr)), 10, 5, RED)
    # --- history card
    y = 562
    card(c, x, y, w, 134, "SPOKEN HISTORY")
    if not S["history"]:
        text_l(c, "Nothing spoken yet", x + 16, y + 52, 0.5, MUTED)
    for k, line in enumerate(list(S["history"])[:4]):
        t = line if len(line) <= 24 else line[:21] + "..."
        text_l(c, t, x + 16, y + 52 + k * 22, 0.5, TEXT if k == 0 else MUTED)


def draw_cursor(c, g, progress):
    px, py = int(g[0]), int(g[1])
    r = 60
    x0, y0, x1, y1 = max(px - r, 0), max(py - r, 0), min(px + r, W), min(py + r, H)
    roi = c[y0:y1, x0:x1]
    glow = roi.copy()
    cv2.circle(glow, (px - x0, py - y0), 44, TEAL, -1, AA)
    cv2.addWeighted(glow, 0.22, roi, 0.78, 0, roi)
    cv2.circle(c, (px, py), 22, TEAL, 2, AA)
    cv2.circle(c, (px, py), 6, TEXT, -1, AA)
    if progress > 0:
        cv2.ellipse(c, (px, py), (34, 34), -90, 0, 360 * min(progress, 1.0), AMBER, 5, AA)


def draw_ui(S, now):
    c = APP_BG.copy ()
    draw_header(c, S, now)
    draw_message(c, S, now)
    for i in range(len(KEYS)):
        draw_key(c, i, S, now)
    draw_side(c, S, now)
    cv2.line(c, (24, 646), (952, 646), mix(BG_BOT, MUTED, 0.3), 1, AA)
    text_l(c, "C calibrate    M mouse test    F fullscreen    + / -  dwell time    Q quit", 24, 672, 0.5, MUTED)
    if cal["cx"] is None and int(now * 1.5) % 2 == 0:
        text_l(c, "Press C to calibrate for best accuracy", 24, 700, 0.55, AMBER)
    else:
        text_l(c, "Hold both eyes closed to trigger an emergency alert", 24, 700, 0.55, mix(RED, TEXT, 0.2))
    if S["gaze"]:
        draw_cursor(c, S["gaze"], S["progress"])
    return c


def draw_calibration(S, idx, t, now):
    c = APP_BG.copy()
    text_c(c, "CALIBRATION", W / 2, 80, 1.3, TEXT, 2)
    text_c(c, "Keep your head still and follow the dot with your eyes only", W / 2, 130, 0.7, MUTED)
    text_c(c, f"Point {idx + 1} of {len(CAL_POINTS)}", W / 2, 168, 0.6, TEAL)
    px, py = int(CAL_POINTS[idx][0] * W), int(CAL_POINTS[idx][1] * H)
    pulse = 18 + int(6 * np.sin(now * 6))
    cv2.circle(c, (px, py), pulse + 16, mix(BG_BOT, TEAL, 0.28), -1, AA)
    cv2.circle(c, (px, py), pulse, TEAL, -1, AA)
    cv2.circle(c, (px, py), 5, PANEL_DARK, -1, AA)
    cv2.ellipse(c, (px, py), (pulse + 24, pulse + 24), -90, 0, 360 * min(t / CAL_TIME, 1), AMBER, 4, AA)
    if S["preview"] is not None:
        c[H - 168:H - 20, W - 288:W - 24] = S["preview"]
        rrect_outline(c, W - 288, H - 168, 264, 148, 8, mix(PANEL, TEAL, 0.5), 1)
    text_l(c, "ESC cancel", 24, H - 24, 0.5, MUTED)
    return c


# ===================================================================== main
mouse_pos = (W // 2, H // 2)


def on_mouse(event, x, y, flags, param):
    global mouse_pos
    mouse_pos = (x, y)


def pick(gaze, prev):
    """Key under the gaze point; sticky on the previous key to stop flicker."""
    def inside(rect, m):
        x, y, w, h = rect
        return x - m <= gaze[0] <= x + w + m and y - m <= gaze[1] <= y + h + m
    if prev is not None and inside(KEYS[prev]["rect"], 22):
        return prev
    for i, b in enumerate(KEYS):
        if inside(b["rect"], 0):
            return i
    return None


def activate(b, S):
    k = b["kind"]
    if k == "phrase":
        S["message"] += b["label"].capitalize() + " "
    elif k == "letter":
        S["message"] += b["label"]
    elif k == "space":
        S["message"] += " "
    elif k == "delete":
        S["message"] = S["message"][:-1]
    elif k == "clear":
        S["message"] = ""
    elif k == "speak":
        text = S["message"].strip()
        if text:
            speak(text.lower())
            S["history"].appendleft(text)
            S["message"] = ""
    S["message"] = S["message"][:MAX_LEN]


def make_preview(frame):
    fh, fw = frame.shape[:2]
    ch = min(fh, int(fw * 9 / 16))
    y0 = (fh - ch) // 2
    return cv2.resize(frame[y0:y0 + ch], (264, 148))


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Missing {MODEL_PATH}. Download it from:\n{MODEL_URL}")
        return
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5, output_face_blendshapes=True)
    landmarker = vision.FaceLandmarker.create_from_options(options)

    is_file = isinstance(SOURCE, str)
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        print("Cannot open video source:", SOURCE)
        return
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, W, H)
    cv2.setMouseCallback(WIN, on_mouse)

    S = dict(message="", hover=None, progress=0.0, flash=None, gaze=None, face_ok=False,
             mouse_mode=False, dwell=DWELL_DEFAULT, blink=0.0, blink_hold=0.0, fps=0.0,
             history=collections.deque(maxlen=4), alert_until=0.0, preview=None)
    t0, last_ts, last_frame = time.monotonic(), -1, time.time()
    last_seen, hover_start, lock_until, alert_cooldown = 0.0, 0.0, 0.0, 0.0
    blink_since = None
    fullscreen = False
    cal_idx, cal_start, cal_data = -1, 0.0, []

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_file:                       # loop test videos
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("Failed to access the camera.")
            break
        frame = cv2.flip(frame, 1)
        now = time.time()
        S["fps"] = 0.9 * S["fps"] + 0.1 / max(now - last_frame, 1e-3)
        last_frame = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int((time.monotonic() - t0) * 1000), last_ts + 1)
        last_ts = ts
        results = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        face = bool(results.face_landmarks)
        raw, blink = None, 0.0
        if face:
            lm = results.face_landmarks[0]
            raw = raw_gaze(lm)
            blink = get_blink(results)
            fh, fw = frame.shape[:2]
            for e in EYES:
                p = (int(lm[e["iris"]].x * fw), int(lm[e["iris"]].y * fh))
                cv2.circle(frame, p, 9, (191, 212, 45), 2, AA)
                cv2.circle(frame, p, 2, (255, 255, 255), -1, AA)
        S["face_ok"], S["blink"] = face, blink
        S["preview"] = make_preview(frame)

        # ------------------------------------------------ calibration screen
        if cal_idx >= 0:
            t = now - cal_start
            if raw and blink < BLINK_FREEZE and t > CAL_SKIP:
                cal_data[cal_idx].append(raw)
            cv2.imshow(WIN, draw_calibration(S, cal_idx, t, now))
            if t > CAL_TIME:
                cal_idx += 1
                cal_start = now
                if cal_idx >= len(CAL_POINTS):
                    finish_calibration(cal_data)
                    cal_idx = -1
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cal_idx = -1
            elif key == ord("q"):
                break
            continue

        # ------------------------------------------------ blink / emergency
        if face and blink > BLINK_ON:
            blink_since = blink_since or now
        else:
            blink_since = None
        S["blink_hold"] = (now - blink_since) if blink_since else 0.0
        if S["blink_hold"] >= BLINK_HOLD and now > alert_cooldown:
            speak("Emergency! The patient needs help immediately.")
            S["history"].appendleft("EMERGENCY ALERT")
            S["alert_until"], alert_cooldown = now + 5.0, now + 8.0

        # ------------------------------------------------ gaze point
        if S["mouse_mode"]:
            S["gaze"] = mouse_pos
        elif raw:
            if blink < BLINK_FREEZE:          # freeze the cursor during blinks
                g = to_screen(*raw)
                old = S["gaze"]
                S["gaze"] = g if old is None else (old[0] + (g[0] - old[0]) * SMOOTH,
                                                   old[1] + (g[1] - old[1]) * SMOOTH)
        else:
            S["gaze"] = None

        # ------------------------------------------------ dwell selection
        cur = pick(S["gaze"], S["hover"]) if S["gaze"] else None
        if cur is not None:
            last_seen = now
            if cur != S["hover"]:
                S["hover"], hover_start = cur, now
        elif now - last_seen > GRACE:
            S["hover"] = None

        S["progress"] = 0.0
        if S["hover"] is not None:
            if now < lock_until or S["blink_hold"] > 0.8:
                hover_start = now
            else:
                S["progress"] = (now - hover_start) / S["dwell"]
        if S["progress"] >= 1.0:
            activate(KEYS[S["hover"]], S)
            S["flash"] = (S["hover"], now)
            lock_until, hover_start, S["progress"] = now + COOLDOWN, now, 0.0

        # ------------------------------------------------ render
        cv2.imshow(WIN, draw_ui(S, now))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("m"):
            S["mouse_mode"] = not S["mouse_mode"]
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key in (ord("+"), ord("=")):
            S["dwell"] = min(3.0, round(S["dwell"] + 0.1, 1))
        elif key == ord("-"):
            S["dwell"] = max(0.6, round(S["dwell"] - 0.1, 1))
        elif key == ord("c"):
            S["mouse_mode"] = False
            cal_idx, cal_start = 0, time.time()
            cal_data = [[] for _ in CAL_POINTS]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
