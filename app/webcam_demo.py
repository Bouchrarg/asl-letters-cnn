"""Démo webcam : détection de la main (MediaPipe), recadrage, puis prédiction de la lettre par le CNN.

    python app/webcam_demo.py             (Q pour quitter, Espace pour ajouter une espace, Retour pour effacer)

Pour une bien meilleure précision sur votre main, lancer d'abord :  python app/calibrate.py
(le modèle calibré models/letter_cnn_calib.pt est alors chargé automatiquement).

La lettre est ajoutée au texte quand elle reste stable une seconde environ.
Si pyttsx3 est installé, la touche Entrée lit le texte à voix haute.
"""
import sys
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import load_model, preprocess  # noqa: E402
import torch  # noqa: E402


@torch.no_grad()
def predict_proba(model, img28):
    return torch.softmax(model(preprocess(img28)), -1)[0].numpy()

HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
            "float16/latest/hand_landmarker.task")
CONF, STABLE, SMOOTH = 0.6, 12, 8


def hand_detector():
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks.python import BaseOptions, vision
    path = ROOT / "models" / "hand_landmarker.task"
    if not path.exists():
        print("Téléchargement du détecteur de main MediaPipe...")
        urllib.request.urlretrieve(HAND_URL, path)
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), num_hands=1))


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def crop_hand(frame, landmarks, margin=0.15):
    """Carré serré autour de la main, en 28 x 28 niveaux de gris contrastés, comme les images du dataset."""
    h, w = frame.shape[:2]
    xs, ys = [p.x * w for p in landmarks], [p.y * h for p in landmarks]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * margin)
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None, None
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = _CLAHE.apply(cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA))
    return cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA), (x0, y0, x1, y1)


def speaker():
    try:
        import pyttsx3
        eng = pyttsx3.init()
        return lambda t: (eng.say(t), eng.runAndWait())
    except Exception:
        return lambda t: print("[voix]", t)


def main():
    import mediapipe as mp
    calib = ROOT / "models" / "letter_cnn_calib.pt"
    model, labels = load_model(calib if calib.exists() else ROOT / "models" / "letter_cnn.pt")
    print("Modèle :", "calibré sur votre main" if calib.exists() else "d'origine (lancer app/calibrate.py pour calibrer)")
    probs = deque(maxlen=SMOOTH)
    det, say = hand_detector(), speaker()
    cap = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    history, text, last = deque(maxlen=STABLE), "", None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        letter, conf = None, 0.0
        if res.hand_landmarks:
            img28, box = crop_hand(frame, res.hand_landmarks[0])
            if img28 is not None:
                probs.append(predict_proba(model, img28))
                p = np.mean(probs, axis=0)          # moyenne sur les dernières images : prédiction plus stable
                k = int(p.argmax())
                letter, conf = labels[k], float(p[k])
                cv2.rectangle(frame, box[:2], box[2:], (0, 200, 255), 2)
                frame[10:122, -122:-10] = cv2.cvtColor(cv2.resize(img28, (112, 112), interpolation=cv2.INTER_NEAREST),
                                                        cv2.COLOR_GRAY2BGR)
        history.append(letter if conf >= CONF else None)
        if letter is None:
            last = None
            probs.clear()
        elif len(history) == STABLE and len(set(history)) == 1 and history[0] not in (None, last):
            text += history[0]
            last = history[0]
        label = f"{letter} {conf:.0%}" if letter else "montrer une main"
        cv2.putText(frame, label, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (30, 30, 30), -1)
        cv2.putText(frame, text[-40:] + "_", (15, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow("Alphabet ASL", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            text += " "
        elif k in (8, 127):
            text = text[:-1]
        elif k in (13, 10):
            say(text)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
