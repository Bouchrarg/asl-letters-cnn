# Reconnaissance de l'alphabet ASL par réseau convolutif (CNN)

Projet de Computer Vision, ENSAM Casablanca, filière IAGI, 2026-2027.

Un réseau de neurones convolutif reconnaît les lettres de l'alphabet de la langue des signes américaine (ASL) à partir d'une image de main. Une démo webcam détecte la main en temps réel avec MediaPipe, la recadre et affiche la lettre reconnue, puis construit un texte qui peut être lu à voix haute.

![Exemples](docs/exemples.png)

---

## Descriptif du projet

### Problématique
La langue des signes est la langue de nombreuses personnes sourdes, mais la plupart des personnes entendantes ne la comprennent pas. L'épellation (alphabet manuel) sert notamment pour les noms propres. L'objectif est de reconnaître automatiquement ces lettres à partir d'une image, première brique d'un traducteur.

### Données
**Sign Language MNIST** (licence CC0) : images 28 × 28 en niveaux de gris de mains formant une lettre.
- 24 lettres : A à Y sans J ni Z (ces deux lettres demandent un mouvement) ;
- 27 455 images d'entraînement (dont 10 % gardées pour la validation) et 7 172 images de test ;
- classes équilibrées (957 à 1 294 images par lettre à l'entraînement).

Le fichier `data/sign_mnist.npz` contient tout le dataset (23 Mo) : rien à télécharger.

### Méthode
1. **Exploration** des images et de la répartition des classes.
2. **Référence** : régression logistique sur les 784 pixels.
3. **CNN** (`model.py`) : 3 blocs de 2 convolutions 3 × 3 + BatchNorm + ReLU + MaxPooling (16, 32, 64 filtres), puis 2 couches denses avec dropout ; 226 120 paramètres.
4. **Entraînement** : augmentation à chaque batch (rotation ±10°, zoom ±10 %, décalage ±2 px, luminosité), AdamW, OneCycle, label smoothing ; 8 époques sur CPU (environ 2 min 30).
5. **Évaluation** sur le jeu de test jamais vu, puis **test de robustesse** avec des perturbations plus fortes que l'entraînement.

---

## Résultats

| Modèle | Précision sur le test (7 172 images) |
|---|---|
| Régression logistique (pixels) | 69,65 % |
| **CNN** | **100,00 %** (0 erreur) |

Temps de prédiction : **0,75 ms par image** sur CPU.

![Courbes](docs/courbes.png)

### Test de robustesse
Le score parfait s'explique en partie par le dataset : les images de test viennent des mêmes prises de vue de départ que l'entraînement. Pour mesurer la vraie solidité du modèle, le jeu de test a été perturbé :

| Perturbation du test | Précision |
|---|---|
| Aucune | 100,0 % |
| Rotation de 20° | 96,2 % |
| Décalage de 4 pixels | 92,9 % |
| Zoom arrière (×0,8) | 98,4 % |
| Flou | 97,8 % |
| Bruit gaussien fort (σ = 0,1) | 26,4 % |
| Main gauche (image miroir) | 15,4 % |

**Lecture :** le modèle est robuste aux variations géométriques et au flou, grâce à l'augmentation de données. En revanche, il est fragile face au bruit (caméra de mauvaise qualité, faible lumière) et ne reconnaît pas la main gauche, car le dataset ne contient que des mains droites. Ces deux points se corrigent en ajoutant le miroir et du bruit à l'augmentation.

![Matrice de confusion](docs/confusion.png)

---

## Structure

```
asl-letters-cnn/
├── notebooks/asl_letters_cnn.ipynb   # notebook complet, déjà exécuté (résultats et graphiques visibles)
├── model.py                          # architecture CNN, prétraitement, augmentation, prédiction
├── app/webcam_demo.py                # démo temps réel (MediaPipe + CNN + synthèse vocale)
├── models/letter_cnn.pt              # modèle entraîné
├── models/metrics.json               # tous les chiffres ci-dessus
├── data/sign_mnist.npz               # dataset complet
└── docs/                             # figures
```

## Utilisation

```bash
pip install -r requirements.txt
jupyter notebook notebooks/asl_letters_cnn.ipynb   # ré-entraîner (environ 3 min sur CPU)
python app/webcam_demo.py                          # démo webcam (optionnelle)
```

Démo webcam : la lettre est ajoutée au texte quand elle reste stable environ une seconde. `Espace` ajoute une espace, `Retour arrière` efface, `Entrée` lit le texte à voix haute, `Q` quitte. Utiliser la main droite, sur un fond uni et bien éclairé, pour se rapprocher des images d'entraînement.

## Limites et perspectives

- Images très simplifiées (28 × 28, fond uni, main centrée) : en conditions réelles, la précision est plus faible que sur le dataset.
- J et Z non couvertes ; uniquement des mains droites ; peu de personnes différentes.
- Pistes : augmentation avec miroir et bruit, apprentissage sur les points clés de la main (MediaPipe) plutôt que sur les pixels, reconnaissance de mots dynamiques avec un modèle de séquences, synthèse vocale pour une traduction complète.

## Équipe

- Bouchra Rguibi
- *(binôme)*

## Licence

Code sous licence MIT. Dataset Sign Language MNIST sous licence CC0.
