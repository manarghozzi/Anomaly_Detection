# Détection d'anomalies industrielles non supervisée sur MVTec AD

Comparaison de plusieurs approches de deep learning (Deep SVDD avec CNN, ResNet18 et ViT, autoencodeur convolutionnel, GAN de type AnoGAN) pour la détection d'anomalies sur le dataset **MVTec AD**, implémentées avec PyTorch. Métrique d'évaluation : **AUROC**.

## Principe

Le cadre est **non supervisé** : les modèles sont entraînés uniquement sur des images normales (`train/good`). À l'inférence, chaque image de test (normale ou défectueuse) reçoit un **score d'anomalie** ; plus le score est élevé, plus l'image s'écarte de ce que le modèle a appris. L'AUROC mesure la capacité du score à séparer images normales et défectueuses, indépendamment de tout seuil.

## Approches comparées

| Script | Modèle | Entrée | Score d'anomalie |
|---|---|---|---|
| `01_deep_svdd_cnn.py` | Deep SVDD, CNN entraîné de zéro | voir le script | distance² au centre |
| `02_autoencoder.py` | Autoencodeur convolutionnel, entraîné de zéro | 128×128, pixels dans [0, 1] | erreur de reconstruction (MSE) |
| `03_resnet18_deep_svdd.py` | ResNet18 pré-entraîné ImageNet + Deep SVDD | 224×224, normalisation ImageNet | distance² au centre |
| `04_vit_deep_svdd.py` | ViT-B/16 pré-entraîné ImageNet + Deep SVDD | 224×224, normalisation ImageNet | distance² au centre |
| `05_anogan.py` | DCGAN + recherche du meilleur vecteur latent par image (type AnoGAN) | 64×64, pixels dans [-1, 1] | erreur résiduelle + erreur de features du discriminateur |
| `06_classification_categories.py` | ResNet18 fine-tuné (classification des catégories d'objets) | 224×224, normalisation ImageNet | sans objet (accuracy, matrice de confusion) |

Le script 06 n'est pas de la détection d'anomalies : il classe l'**objet** (bottle, cable, screw…) et sert d'expérience complémentaire.

## Résultats (catégorie « bottle »)

| Modèle | AUROC |
|---|---|
| Deep SVDD, CNN | **0.9945**|
| Autoencodeur convolutionnel | **0.8052**|
| ResNet18 + Deep SVDD | **0,9937** |
| ViT-B/16 + Deep SVDD | **0.9963** |
| AnoGAN | **0.8869** |

## Détails d'implémentation

- **Deep SVDD (ResNet18, ViT)** : le centre `c` est la moyenne des projections des images normales ; tête de projection linéaire **sans biais** (espace latent de dimension 128) pour éviter l'effondrement vers une solution constante ; seul le dernier bloc du backbone est entraîné (`layer4` pour ResNet18, le 12ᵉ bloc pour ViT-B/16) ; Adam, learning rate 1e-4, 50 epochs. Le centre est sauvegardé avec le modèle, car il est indispensable à l'inférence.
- **Autoencodeur** : encodeur de 4 convolutions (goulot de 256×8×8), décodeur symétrique avec convolutions transposées et Sigmoid en sortie ; perte MSE ; Adam, learning rate 1e-3, 50 epochs.
- **AnoGAN** : DCGAN (vecteur latent de dimension 100, 100 epochs, learning rate 2e-4). À l'inférence, le vecteur latent `z` est optimisé par descente de gradient (200 pas) pour **chaque** image de test, ce qui rend l'évaluation lente.
- **Prétraitement vs pré-entraînement** : le prétraitement (redimensionnement, normalisation) est distinct du pré-entraînement sur ImageNet. Les modèles pré-entraînés exigent la normalisation ImageNet ; l'autoencodeur et le GAN, entraînés de zéro, utilisent respectivement [0, 1] et [-1, 1] (cohérent avec la sortie Tanh du générateur).
- **Reproductibilité** : graine aléatoire fixée à 42 dans chaque script.

## Installation

Python 3.9 ou supérieur.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Les poids pré-entraînés (ResNet18, ViT-B/16) sont téléchargés automatiquement par torchvision au premier lancement (connexion internet requise). Un GPU est utilisé s'il est disponible ; sinon les scripts tournent sur CPU, plus lentement.

## Données

Télécharger MVTec AD sur le [site officiel](https://www.mvtec.com/company/research/datasets/mvtec-ad) et placer les catégories dans un dossier `dataset/` à la racine du projet :

```
dataset/
├── bottle/
│   ├── train/good/
│   └── test/
│       ├── good/
│       ├── broken_large/
│       └── ...
├── cable/
└── ...
```

Le dataset n'est **pas** inclus dans ce dépôt.

## Utilisation

Chaque script s'exécute seul. Les paramètres (catégorie, nombre d'epochs, taille d'image, learning rate…) se règlent dans le dictionnaire `CONFIG` en haut du fichier ; la catégorie par défaut est `bottle`.

```bash
python 02_autoencoder.py
python 03_resnet18_deep_svdd.py
python 04_vit_deep_svdd.py
python 05_anogan.py
python 06_classification_categories.py   # nécessite plusieurs catégories dans dataset/
```

Chaque script entraîne le modèle, sauvegarde un checkpoint (`.pth`) puis affiche l'AUROC sur le jeu de test. Le script 06 enregistre en plus `training_curves.png` et `confusion_matrix.png`.

## Limites et pistes d'amélioration

- Les expériences portent sur une seule catégorie (« bottle ») ; une évaluation sur les 15 catégories de MVTec AD serait plus représentative.
- Les scores sont globaux (un score par image) : il n'y a pas de localisation des défauts. Un score par patchs avec le ViT permettrait de produire des cartes d'anomalie.
- Un seul entraînement par modèle (graine 42) : pas d'estimation de la variance entre exécutions.

## Références

- Bergmann et al., *MVTec AD, a Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Ruff et al., *Deep One-Class Classification* (Deep SVDD), ICML 2018.
- Schlegl et al., *Unsupervised Anomaly Detection with Generative Adversarial Networks to Guide Marker Discovery* (AnoGAN), IPMI 2017.
- Radford et al., *Unsupervised Representation Learning with Deep Convolutional GANs* (DCGAN), ICLR 2016.
- Dosovitskiy et al., *An Image is Worth 16x16 Words* (ViT), ICLR 2021.

## Licence

Code sous licence MIT (voir `LICENSE`). Le dataset MVTec AD est distribué par MVTec Software GmbH sous licence CC BY-NC-SA 4.0 (usage non commercial) et reste soumis à sa propre licence.

MVTec AD : CC BY-NC-SA 4.0 (usage non commercial). Le dataset n'est pas inclus dans ce dépôt.
