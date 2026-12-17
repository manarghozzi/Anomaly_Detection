# Détection d'anomalies industrielles sur MVTec AD : comparaison de 5 approches

Comparaison de plusieurs architectures de deep learning pour la détection d'anomalies **non supervisée** sur MVTec AD : les modèles sont entraînés uniquement sur des images normales (`train/good`) et évalués sur des images normales et défectueuses. Métrique principale : **AUROC**.

## Approches comparées
| Script | Modèle | Entrée | Score d'anomalie |
|---|---|---|---|
| `01_deep_svdd_cnn.py` | Deep SVDD, CNN entraîné de zéro | à compléter | distance² au centre |
| `02_autoencoder.py` | Autoencodeur convolutionnel (de zéro) | 128×128, pixels dans [0,1] | erreur de reconstruction (MSE) |
| `03_resnet18_deep_svdd.py` | ResNet18 pré-entraîné ImageNet + Deep SVDD | 224×224, normalisation ImageNet | distance² au centre |
| `04_vit_deep_svdd.py` | ViT-B/16 pré-entraîné ImageNet + Deep SVDD | 224×224, normalisation ImageNet | distance² au centre |
| `05_anogan.py` | DCGAN + recherche du meilleur vecteur z (type AnoGAN) | 64×64, pixels dans [-1,1] | erreur résiduelle + erreur de features du discriminateur |

Bonus : `06_classification_categories.py` n'est pas de la détection d'anomalies : c'est un ResNet18 fine-tuné qui classe l'**objet** (catégories MVTec AD), avec courbes d'entraînement et matrice de confusion.

## Détails de mise en œuvre
- **Deep SVDD** (03, 04) : le centre `c` est la moyenne des projections sur les images normales ; tête de projection linéaire sans biais (latent 128) ; seul le dernier bloc du backbone est entraîné (layer4 pour ResNet18, dernier des 12 blocs pour ViT-B/16) ; Adam, lr 1e-4, 50 epochs.
- **Autoencodeur** (02) : encodeur 4 blocs conv (goulot 256×8×8), décodeur symétrique, Sigmoid en sortie ; Adam lr 1e-3, 50 epochs.
- **AnoGAN** (05) : DCGAN (latent 100, 100 epochs, lr 2e-4). À l'inférence, `z` est optimisé par descente de gradient (200 pas) pour chaque image de test.

## Résultats (catégorie « bottle », AUROC)
| Modèle | AUROC |
|---|---|
| Deep SVDD CNN | à compléter |
| Autoencodeur | à compléter |
| ResNet18 + Deep SVDD | 0,9937 |
| ViT-B/16 + Deep SVDD | à compléter |
| AnoGAN | à compléter |

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Les poids pré-entraînés (ResNet18, ViT-B/16) sont téléchargés automatiquement par torchvision au premier lancement (connexion internet nécessaire).

## Données
Télécharger MVTec AD sur le [site officiel](https://www.mvtec.com/company/research/datasets/mvtec-ad) et le placer dans `dataset/` :
```
dataset/
└── bottle/
    ├── train/good/
    └── test/
```

## Utilisation
Chaque script se lance seul ; la catégorie se règle dans le dictionnaire `CONFIG` en haut du fichier (par défaut `bottle`).
```bash
python 02_autoencoder.py
python 03_resnet18_deep_svdd.py
python 04_vit_deep_svdd.py
python 05_anogan.py
python 06_classification_categories.py   # nécessite plusieurs catégories dans dataset/
```

## Licence du dataset
MVTec AD : CC BY-NC-SA 4.0 (usage non commercial). Le dataset n'est pas inclus dans ce dépôt.
