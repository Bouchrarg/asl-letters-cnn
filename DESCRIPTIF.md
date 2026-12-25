# Descriptif du projet : reconnaissance de l'alphabet ASL par CNN

**Module :** Computer Vision, ENSAM Casablanca, filière IAGI, 2026-2027
**Équipe :** Bouchra Rguibi, *(binôme)*

## 1. Contexte et problématique

La langue des signes est la langue principale de nombreuses personnes sourdes ou malentendantes, mais la grande majorité des personnes entendantes ne la comprend pas. L'alphabet manuel (épellation) sert en particulier pour les noms propres et les mots sans signe dédié.

**Objectif :** reconnaître automatiquement une lettre de l'alphabet de la langue des signes américaine (ASL) à partir d'une image de main, avec un modèle fiable, rapide et dont on comprend les décisions. C'est la première brique d'un futur traducteur langue des signes vers texte et voix.

## 2. Données

- **Dataset :** Sign Language MNIST (licence CC0).
- **Images :** 28 × 28 pixels en niveaux de gris, main centrée sur fond simple.
- **Classes :** 24 lettres, de A à Y sans J ni Z (ces deux lettres demandent un mouvement, impossible à saisir sur une image fixe).
- **Volume :** 27 455 images d'entraînement (dont 10 %, soit 2 746, gardées pour la validation) et 7 172 images de test.
- **Équilibre :** de 957 à 1 294 images par lettre à l'entraînement, donc la précision est une métrique adaptée.

## 3. Méthode

### 3.1 Référence
Une régression logistique sur les 784 pixels donne un point de comparaison : **69,65 %** de précision sur le test. Un modèle linéaire qui regarde chaque pixel isolément ne suffit pas.

### 3.2 Modèle : réseau convolutif (CNN)
- 3 blocs de 2 convolutions 3 × 3, normalisation (BatchNorm), activation ReLU et max-pooling, avec 16, 32 puis 64 filtres. L'image passe de 28 × 28 à 3 × 3.
- 2 couches denses (256 neurones) avec dropout de 0,4 pour limiter le sur-apprentissage.
- 226 120 paramètres au total : un modèle léger, entraînable sur un simple processeur.

### 3.3 Entraînement
- Optimiseur AdamW, taux d'apprentissage OneCycle (montée puis descente), label smoothing de 0,1.
- 8 époques, environ 2 min 30 sur CPU, en gardant l'époque avec la meilleure précision de validation.
- **Augmentation de données** à chaque batch : miroir, rotation ±10°, zoom ±10 %, décalage ±2 pixels, luminosité, flou léger et bruit gaussien.

### 3.4 Démarche d'amélioration : test de robustesse
Le jeu de test provient des mêmes prises de vue que l'entraînement : un score parfait ne garantit pas un bon comportement avec une vraie caméra. Nous avons donc perturbé les images de test (rotation de 20°, décalage de 4 pixels, zoom, flou, bruit fort, main gauche par effet miroir).

- **Version 1** (augmentation géométrique seule) : très bonne sur les variations géométriques, mais seulement **26,4 %** avec du bruit et **15,4 %** sur une main gauche, car le dataset ne contient que des mains droites.
- **Correction :** ajout du miroir, du bruit et du flou à l'augmentation, puis ré-entraînement.
- **Version 2 :** **98,0 %** avec du bruit et **99,6 %** sur une main gauche. La robustesse moyenne sur les 7 conditions passe de **75,3 % à 94,2 %**.
- **Contrepartie :** la v2 perd un peu sur les fortes rotations (96,2 % → 85,5 %) et les décalages (92,9 % → 82,4 %), car le même petit modèle doit couvrir plus de variations en 8 époques.

### 3.5 Interprétabilité : Grad-CAM
Grad-CAM met en évidence les zones de l'image qui ont compté pour la décision : on pondère les activations de la dernière couche de convolution par le gradient de la classe prédite. Le modèle se concentre sur les doigts et la paume. Pour la lettre W, une partie de l'attention porte sur le bord de l'image, ce qui révèle un risque d'appui sur le fond.

## 4. Résultats

| Indicateur | Valeur |
|---|---|
| Précision test, régression logistique | 69,65 % |
| **Précision test, CNN** | **99,99 %** (1 erreur sur 7 172 : un E pris pour un S) |
| Robustesse moyenne (7 perturbations), v1 puis v2 | 75,3 % puis **94,2 %** |
| Temps de prédiction d'une image (CPU) | 0,67 ms |

## 5. Démonstration temps réel

Un script de démo (`app/webcam_demo.py`) détecte la main dans le flux de la webcam avec MediaPipe, la recadre, la convertit au format du dataset (28 × 28, niveaux de gris) et affiche la lettre prédite. Une lettre stable pendant environ une seconde est ajoutée au texte, qui peut être lu à voix haute.

## 6. Limites

- Images d'entraînement très simplifiées (petite taille, fond uni, main centrée) : la précision en conditions réelles sera plus faible que sur le dataset.
- J et Z non couvertes ; peu de personnes différentes dans les photos d'origine.
- Sensibilité accrue aux fortes rotations et décalages dans la version 2.

## 7. Perspectives

- Entraînement plus long et images avec des fonds et des éclairages variés.
- Apprentissage sur les points clés de la main (MediaPipe) plutôt que sur les pixels, pour s'affranchir du fond.
- Reconnaissance de mots dynamiques avec un modèle de séquences (LSTM ou Transformer).
- Traduction complète vers une phrase et une voix (LLM et synthèse vocale).

## 8. Outils

Python, PyTorch, scikit-learn, NumPy, Matplotlib, OpenCV, MediaPipe, Jupyter.
