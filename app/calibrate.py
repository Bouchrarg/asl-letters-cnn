"""Calibration sur votre main : quelques secondes d'images par lettre, puis ré-entraînement rapide (CPU, ~1 min).

    python app/calibrate.py                    # lettres par défaut : A B C D E F G H I K L O V W Y
    python app/calibrate.py --letters ABCLVY   # choisir ses lettres (A-Y sans J ni Z)

Pour chaque lettre : faire la forme, appuyer sur ESPACE, puis bouger un peu la main (distance, angle)
pendant la capture (60 images). Q pour arrêter et entraîner avec ce qui est déjà capturé.
Le modèle produit, models/letter_cnn_calib.pt, est chargé automatiquement par webcam_demo.py.
Les lettres non calibrées restent reconnues grâce aux images du dataset mélangées à l'entraînement.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
from model import LABELS, RAW_TO_IDX, augment, load_model  # noqa: E402
from webcam_demo import crop_hand, hand_detector  # noqa: E402

PER_LETTER = 60


def capture(letters, camera=0):
    import mediapipe as mp
    det = hand_detector()
    cap = cv2.VideoCapture(camera)
    X, y = [], []
    for L in letters:
        got, recording = 0, False
        while got < PER_LETTER:
            ok, frame = cap.read()
            if not ok:
                return X, y
            frame = cv2.flip(frame, 1)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if res.hand_landmarks:
                img28, box = crop_hand(frame, res.hand_landmarks[0])
                if img28 is not None:
                    cv2.rectangle(frame, box[:2], box[2:], (0, 200, 255), 2)
                    if recording:
                        X.append(img28)
                        y.append(LABELS.index(L))
                        got += 1
            msg = f"Lettre {L} : {got}/{PER_LETTER}" + ("" if recording else "  (ESPACE pour capturer)")
            cv2.putText(frame, msg, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.imshow("Calibration", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                recording = True
            elif k == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return X, y
    cap.release()
    cv2.destroyAllWindows()
    return X, y


def finetune(X_own, y_own, epochs=6):
    model, labels = load_model(ROOT / "models" / "letter_cnn.pt")
    d = np.load(ROOT / "data" / "sign_mnist.npz")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d["x_train"]), 4000, replace=False)           # garder la mémoire du dataset
    X_ds = d["x_train"][idx]
    y_ds = np.array([RAW_TO_IDX[v] for v in d["y_train"][idx]])
    X_own, y_own = np.stack(X_own), np.array(y_own)
    reps = max(1, 4000 // max(len(X_own), 1))                           # équilibrer : vos images comptent autant
    X = np.concatenate([X_ds, np.repeat(X_own, reps, 0)])
    y = np.concatenate([y_ds, np.repeat(y_own, reps)])
    Xt = torch.from_numpy(X.astype(np.float32) / 255.0)[:, None]
    yt = torch.from_numpy(y)
    own_t = torch.from_numpy(X_own.astype(np.float32) / 255.0)[:, None]

    def acc_own():
        model.eval()
        with torch.no_grad():
            return float((model(own_t).argmax(1).numpy() == y_own).mean())

    print(f"Précision sur vos images avant calibration : {acc_own():.1%}")
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            loss = crit(model(augment(Xt[b])), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"  époque {ep + 1}/{epochs} | loss {loss.item():.3f}")
    print(f"Précision sur vos images après calibration : {acc_own():.1%}")
    torch.save({"state_dict": model.state_dict(), "labels": labels}, ROOT / "models" / "letter_cnn_calib.pt")
    np.savez_compressed(ROOT / "data" / "calibration.npz", x=X_own, y=y_own)
    print("Modèle calibré enregistré : models/letter_cnn_calib.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--letters", default="ABCDEFGHIKLOVWY")
    p.add_argument("--camera", type=int, default=0)
    a = p.parse_args()
    letters = [c for c in a.letters.upper() if c in LABELS]
    X, y = capture(letters, a.camera)
    if len(X) < 20:
        sys.exit("Pas assez d'images capturées.")
    finetune(X, y)
