import argparse
import collections
import csv
import os
import time
import cv2
import numpy as np
import torch
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from dataset import LETTERS, make_eval_transform
from model import make_model

# usage: python src\demo.py --ckpt checkpoints\best_final.pt
# word test: python src\demo.py --ckpt checkpoints\best_final.pt --words word_lists\test_words.txt --signer p2
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--hold", type=int, default=8)       # frames the same letter must hold
parser.add_argument("--conf", type=float, default=0.6)   # minimum softmax probability
parser.add_argument("--words", default=None)             # word test mode: file with one word per line
parser.add_argument("--signer", default="unknown")
args = parser.parse_args()

# --- model ---
ck = torch.load(args.ckpt, map_location="cpu")
model = make_model(ck["arch"], len(LETTERS), pretrained=False)
model.load_state_dict(ck["state"])
model.eval()
tf = make_eval_transform(ck["img_size"], ck["arch"] != "cnn")

# --- MediaPipe hand detector (video mode) ---
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)


def crop_hand(frame, landmarks, margin=0.25, size=64):
    """Same cropping as extract_crops.py: square around the hand, margin, 64x64."""
    h, w = frame.shape[:2]
    pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    half = max(x_max - x_min, y_max - y_min) / 2 * (1 + margin)
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None, None
    return cv2.resize(frame[y0:y1, x0:x1], (size, size)), (x0, y0, x1, y1)


words = None
if args.words:
    words = [w.strip().upper() for w in open(args.words) if w.strip()]
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", f"word_test_{args.signer}.csv")
    new_file = not os.path.exists(out_path)
    out_file = open(out_path, "a", newline="")
    writer = csv.writer(out_file)
    if new_file:
        writer.writerow(["signer", "target", "raw"])
word_idx = 0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open the camera")
    raise SystemExit

history = collections.deque(maxlen=args.hold)
armed = True
text = ""
last_ts = 0

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view, same as the recorded data

        ts = max(int(time.time() * 1000), last_ts + 1)  # timestamps must keep increasing
        last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        letter, prob = None, 0.0
        if result.hand_landmarks:
            crop, box = crop_hand(frame, result.hand_landmarks[0])
            if crop is not None:
                if result.handedness[0][0].category_name == "Left":
                    crop = cv2.flip(crop, 1)  # one canonical hand, as in training
                tensor = tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0)
                with torch.no_grad():
                    probs = torch.softmax(model(tensor), dim=1)[0]
                p, idx = probs.max(0)
                letter, prob = LETTERS[int(idx)], float(p)
                cv2.rectangle(frame, box[:2], box[2:], (0, 255, 0), 2)

        # a letter counts only if it is confident; None means "no usable prediction"
        history.append(letter if prob >= args.conf else None)
        stable = (len(history) == args.hold and history[0] is not None
                  and history.count(history[0]) == args.hold)
        if stable and armed:
            text += history[0]
            armed = False
        if not stable:
            armed = True  # run broken: the same letter may be committed again

        # --- display ---
        shown = f"{letter} ({prob:.2f})" if letter else "no hand"
        cv2.putText(frame, shown, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if words:
            target = words[word_idx]
            cv2.putText(frame, f"Spell: {target}  ({word_idx + 1}/{len(words)})  Enter = next",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, text, (20, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.imshow("sign to text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == 32:
            text += " "
        elif key == 8:
            text = text[:-1]
        elif key == ord("c"):
            text = ""
        elif key == 13 and words:  # Enter: save this attempt, go to the next word
            writer.writerow([args.signer, words[word_idx], text])
            out_file.flush()
            text = ""
            word_idx += 1
            if word_idx >= len(words):
                print("all words done")
                break

cap.release()
cv2.destroyAllWindows()
