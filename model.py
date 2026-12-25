"""Modèle CNN et fonctions partagées entre le notebook et la démo webcam."""
import string

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Sign Language MNIST : étiquettes 0 à 24 pour A à Y, sans J (9) ni Z (25), qui demandent un mouvement
LABELS = [c for c in string.ascii_uppercase if c not in "JZ"]          # 24 lettres
RAW_TO_IDX = {ord(c) - ord("A"): i for i, c in enumerate(LABELS)}      # étiquette du dataset -> indice 0..23


class LetterCNN(nn.Module):
    """3 blocs convolution + normalisation + pooling, puis 2 couches denses."""

    def __init__(self, n_classes=24, drop=0.4):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))  # 28 -> 14 -> 7 -> 3
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(64 * 3 * 3, 256), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def preprocess(gray28):
    """Image (28, 28) uint8 en niveaux de gris -> tenseur (1, 1, 28, 28) dans [0, 1]."""
    return torch.from_numpy(np.asarray(gray28, np.float32) / 255.0)[None, None]


def augment(x):
    """Augmentation sur un batch (B, 1, 28, 28) : rotation ±10°, zoom ±10 %, décalage ±2 px, luminosité."""
    B = x.shape[0]
    ang = (torch.rand(B) - 0.5) * 2 * np.deg2rad(10)
    sc = 1 + (torch.rand(B) - 0.5) * 0.2
    tx, ty = [(torch.rand(B) - 0.5) * 2 * (2 / 14) for _ in range(2)]
    theta = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                         torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1)) + (torch.rand(B, 1, 1, 1) - 0.5) * 0.2
    return x.clamp(0, 1)


def load_model(path="models/letter_cnn.pt"):
    ckpt = torch.load(path, map_location="cpu")
    m = LetterCNN(len(ckpt["labels"]))
    m.load_state_dict(ckpt["state_dict"])
    return m.eval(), ckpt["labels"]


@torch.no_grad()
def predict(model, labels, gray28):
    p = torch.softmax(model(preprocess(gray28)), -1)[0]
    i = int(p.argmax())
    return labels[i], float(p[i])
