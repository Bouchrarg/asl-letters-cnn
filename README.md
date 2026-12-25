# Reconnaissance de l'alphabet ASL par réseau convolutif (CNN)

Projet de Computer Vision, ENSAM Casablanca, filière IAGI, 2026-2027.

Un réseau de neurones convolutif reconnaît les 24 lettres statiques de l'alphabet de la langue des signes américaine (ASL) à partir d'une image de main. Le projet va au-delà du score sur le jeu de test : il mesure la robustesse du modèle, corrige les faiblesses trouvées et visualise ce que le réseau regarde (Grad-CAM). Une démo webcam détecte la main en temps réel avec MediaPipe et affiche la lettre reconnue.

Le descriptif complet du projet, prêt à reprendre dans le rapport, est dans **[DESCRIPTIF.md](DESCRIPTIF.md)**.

![Exemples](docs/exemples.png)

## Résultats clés

| Modèle | Précision sur le test (7 172 images) |
|---|---|
| Régression logistique (pixels) | 69,65 % |
| **CNN** (226 120 paramètres) | **99,99 %** (1 erreur) |

Temps de prédiction : **0,67 ms par image** sur CPU. Entraînement : 8 époques, environ 2 min 30 sur CPU.

### Robustesse avant / après correction

Le jeu de test vient des mêmes prises de vue que l'entraînement : on perturbe donc les images pour mesurer la vraie solidité du modèle. La v1 s'effondrait sur la main gauche et le bruit ; la v2 ajoute le miroir, le bruit et un flou léger à l'augmentation.

| Perturbation du test | v1 | v2 (corrigée) |
|---|---|---|
| Aucune | 100,0 % | 99,99 % |
| Rotation de 20° | 96,2 % | 85,5 % |
| Décalage de 4 pixels | 92,9 % | 82,4 % |
| Zoom arrière (×0,8) | 98,4 % | 94,5 % |
| Flou | 97,8 % | 99,7 % |
| Bruit gaussien fort (σ = 0,1) | **26,4 %** | **98,0 %** |
| Main gauche (image miroir) | **15,4 %** | **99,6 %** |
| **Moyenne** | **75,3 %** | **94,2 %** |

![Robustesse](docs/robustesse.png)

Contrepartie honnête : la v2 est un peu moins robuste aux fortes rotations et décalages. Avec le même petit modèle et le même nombre d'époques, elle doit couvrir des variations plus nombreuses ; un entraînement plus long réduirait cet écart.

### Ce que regarde le modèle (Grad-CAM)

![Grad-CAM](docs/gradcam.png)

Le réseau se concentre sur les doigts et la paume. Pour W, une partie de l'attention part sur le bord de l'image : le modèle peut s'appuyer sur le fond, point à surveiller avec des données plus variées.

![Matrice de confusion](docs/confusion.png)

---

## Structure

```
asl-letters-cnn/
├── DESCRIPTIF.md                     # descriptif complet du projet (pour le rapport)
├── notebooks/asl_letters_cnn.ipynb   # notebook complet, déjà exécuté (résultats et graphiques visibles)
├── model.py                          # CNN, augmentation, perturbations de test, Grad-CAM, prédiction
├── app/webcam_demo.py                # démo temps réel (MediaPipe + CNN + synthèse vocale)
├── models/letter_cnn.pt              # modèle entraîné (v2)
├── models/metrics.json               # tous les chiffres
├── data/sign_mnist.npz               # dataset complet (23 Mo)
└── docs/                             # figures
```

## Utilisation

```bash
pip install -r requirements.txt
jupyter notebook notebooks/asl_letters_cnn.ipynb   # ré-entraîner et tout recalculer (environ 4 min sur CPU)
python app/webcam_demo.py                          # démo webcam (optionnelle)
```

Démo webcam : la lettre est ajoutée au texte quand elle reste stable environ une seconde. `Espace` ajoute une espace, `Retour arrière` efface, `Entrée` lit le texte à voix haute, `Q` quitte. Fond uni et bon éclairage recommandés.

## Équipe

- Bouchra Rguibi
- *(binôme)*

## Licence

Code sous licence MIT. Dataset Sign Language MNIST sous licence CC0.
