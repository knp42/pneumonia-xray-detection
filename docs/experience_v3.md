# Expérience v3 : recadrer les radios sur les poumons (détails)

> **Le modèle retenu pour l'application reste la v2** (AUC 0,992 contre 0,982 pour la v3, et moitié moins de fausses alertes). Ce document détaille l'expérience v3 pour que d'autres puissent la comprendre et la reproduire. Retour au [README principal](../README.md).

Modèle de deep learning (DenseNet121, PyTorch) qui classe une radiographie thoracique en **normale** ou **pneumonie**.
La version 3 recadre d'abord chaque radio sur les poumons, pour que le modèle s'appuie sur la zone pulmonaire plutôt que sur les bords de l'image, les marqueurs ou l'abdomen.

> ⚠️ **Projet d'apprentissage et de recherche. Ce n'est pas un outil de diagnostic médical.** Il n'a été validé ni cliniquement ni sur des données externes, et il ne remplace pas la lecture d'un radiologue ou d'un médecin.

---

## Objectif

1. Détecter la pneumonie sur des radiographies thoraciques avec une **sensibilité élevée** (rater le moins de pneumonies possible).
2. Corriger le principal défaut observé en v2 : sur les pneumonies manquées, les cartes Grad-CAM montraient que le modèle regardait souvent **hors des poumons**.
3. Comparer v2 et v3 **à l'identique** : mêmes patients en test, même règle de choix du seuil.

## Données

- Jeu public Kaggle **Chest X-Ray Images (Pneumonia)** (`paultimothymooney/chest-xray-pneumonia`), téléchargé avec `kagglehub`.
- **5 856 images** provenant de **3 189 patients**, deux classes : `normal` et `pneumonie`.
- Le découpage d'origine du jeu Kaggle n'est pas utilisé. Les images sont regroupées puis **séparées par patient** (`GroupShuffleSplit`, graine 42), pour qu'un même patient n'apparaisse jamais dans deux ensembles :

| Ensemble | Images |
|---|---|
| Entraînement (70 %) | 4 095 |
| Validation (15 %) | 942 |
| Test (15 %) | 819 (258 normales, 561 pneumonies) |

Le découpage est strictement le même en v2 et en v3.

## Méthode

### 1. Segmentation et recadrage des poumons (nouveau en v3)

- Les deux poumons sont segmentés automatiquement avec le **PSPNet pré-entraîné de `torchxrayvision`** (entraîné sur ChestX-Det).
- Chaque radio est recadrée sur la boîte qui entoure les deux poumons, avec une **marge de 5 %**.
- Si les poumons détectés couvrent moins de **5 % de l'image**, la segmentation est jugée ratée et la radio est gardée entière. Sur un échantillon de 300 radios, cela concerne **0,7 %** des cas.
- Les boîtes et les masques sont enregistrés dans `segmentation_poumons.npz` pour ne pas refaire ce calcul.

### 2. Prétraitement et augmentation

- Redimensionnement en **224 × 224**, normalisation ImageNet (moyenne `[0.485, 0.456, 0.406]`, écart-type `[0.229, 0.224, 0.225]`).
- Augmentations à l'entraînement : rotation aléatoire de ±10°, recadrage aléatoire (85 à 100 % de l'image), variation de luminosité et de contraste (±20 %).

### 3. Architecture

- **DenseNet121** pré-entraîné sur ImageNet (`torchvision`).
- Tête de classification remplacée par `Dropout(0.3)` puis une couche linéaire à 2 sorties.
- Même architecture qu'en v2 : seule l'entrée change (radio entière en v2, poumons recadrés en v3).

### 4. Entraînement

- Fonction de perte : entropie croisée **pondérée** selon la fréquence des classes (les pneumonies sont majoritaires).
- Optimiseur Adam, lots de 32 images, graine 42, GPU T4 sur Google Colab.
- **Phase 1** : seule la tête est entraînée, 5 époques, taux d'apprentissage 1e-3.
- **Phase 2** : affinage du dernier bloc dense (`denseblock4` et `norm5`), taux d'apprentissage 1e-4, 12 époques au maximum avec arrêt anticipé (patience 4). L'entraînement s'est arrêté à l'époque 7 ; le meilleur modèle (perte de validation 0,169) a été obtenu à l'époque 3.
- Le modèle retenu est celui qui a la plus faible perte sur la validation.

### 5. Choix du seuil de décision

Le seuil est choisi sur l'ensemble de **validation**, pas sur le test : c'est le seuil le plus haut qui atteint une **sensibilité de 97 %**, plafonné à 0,5. La même règle est appliquée à la v2 et à la v3.

- Seuil v2 : 0,463
- Seuil v3 : **0,182**

## Résultats sur le test (819 radios)

| Modèle | Seuil | Sensibilité | Spécificité | Exactitude | AUC | Pneumonies ratées | Fausses alertes |
|---|---|---|---|---|---|---|---|
| v2 (radio entière) | 0,463 | 93,8 % | **95,3 %** | 94,3 % | **0,992** | 35 | **12** |
| v3 (poumons recadrés) | 0,182 | **95,7 %** | 91,5 % | 94,4 % | 0,982 | **24** | 22 |

### Où regarde le modèle ? (Grad-CAM)

Part moyenne de l'attention Grad-CAM qui tombe dans le masque des poumons :

| Modèle | Toutes les radios du test | Pneumonies ratées |
|---|---|---|
| v2 (radio entière) | 37,1 % | 43,0 % |
| v3 (poumons recadrés) | 41,8 % | 32,8 % |

## Interprétation

- **La v3 rate moins de pneumonies** : 24 au lieu de 35 sur 561, soit une sensibilité qui passe de 93,8 % à 95,7 %.
- **Ce gain a un prix** : 22 fausses alertes au lieu de 12 sur 258 radios normales (spécificité de 95,3 % à 91,5 %). L'exactitude globale reste la même (94,4 % contre 94,3 %).
- **La v3 ne sépare pas mieux les deux classes** : son AUC est légèrement plus basse (0,982 contre 0,992). Une bonne partie du gain de sensibilité vient donc du seuil plus bas choisi sur la validation, et pas d'un modèle globalement meilleur.
- **L'attention sur les poumons progresse, mais modestement** (37,1 % → 41,8 %). Même en v3, plus de la moitié de l'attention tombe encore hors du masque pulmonaire, en partie parce que le recadrage garde le médiastin, le cœur et une marge autour des poumons.
- Les pneumonies que la v3 rate encore sont justement celles où son attention sur les poumons est la plus faible (32,8 %), ce qui suggère des pistes d'amélioration (masquage des zones hors poumons, plus de données variées).
- Aucune des deux versions n'atteint sur le test la sensibilité visée de 97 % sur la validation.

Pour un usage de tri, où rater une pneumonie coûte plus cher qu'une fausse alerte, la v3 offre un meilleur compromis. Ce choix reste à discuter avec des cliniciens.

## Limites

- **Un seul jeu de données**, sans validation externe : les performances sur des radios d'autres hôpitaux, d'autres appareils ou d'autres populations ne sont pas connues.
- **Un seul découpage et une seule graine** : aucun intervalle de confiance n'est calculé, et l'écart entre v2 et v3 (11 pneumonies ratées en moins) porte sur de petits effectifs.
- Le modèle ne distingue pas les pneumonies bactériennes et virales, et ne connaît pas les autres maladies pulmonaires (tuberculose, COVID-19, cancer…).
- La mesure d'attention Grad-CAM est approximative (carte de faible résolution, masques enregistrés en 128 × 128).
- En usage réel, la radio doit passer par **la même segmentation et le même recadrage** qu'à l'entraînement.

## Fichiers du projet

| Fichier | Contenu |
|---|---|
| `CNN_Xray_v3_recadrage_poumons.ipynb` | Notebook Colab complet de la v3 : données, segmentation, entraînement, évaluation, Grad-CAM |
| `CNN_Xray_v2.1.ipynb` | Notebook de la v2 (radio entière), modèle utilisé par l'application |
| `docs/v3_recadrage_poumons.png` | Exemples de segmentation et de recadrage |
| `docs/v3_comparaison_gradcam.png` | Cartes Grad-CAM v2 et v3 sur les mêmes radios |

Les poids de la v3 ne sont pas publiés dans ce dépôt : le notebook les régénère.

## Reproduire l'entraînement

1. Ouvrir `CNN_Xray_v3_recadrage_poumons.ipynb` dans Google Colab.
2. Choisir un GPU : *Exécution > Modifier le type d'exécution > GPU (T4)*.
3. Laisser `ENTRAINER = True` pour réentraîner (environ 40 à 60 minutes au total), ou mettre `False` pour recharger le modèle déjà sauvegardé.
4. *Exécution > Tout exécuter*. Le notebook monte Google Drive, télécharge les données avec `kagglehub`, installe `torchxrayvision` et enregistre les fichiers dans `projet_xray_pneumonie/v3`.

La comparaison avec la v2 a besoin du modèle v2 (`meilleur_modele.pt`, produit par `CNN_Xray_v2.1.ipynb`) dans le dossier `projet_xray_pneumonie` de Google Drive.

Dépendances principales : `torch`, `torchvision`, `torchxrayvision`, `kagglehub`, `scikit-learn`, `pandas`, `numpy`, `Pillow`, `opencv-python`, `matplotlib`.

## Pistes pour la suite

- Valider le modèle sur un jeu de radios externe, idéalement issu d'autres hôpitaux et d'autres populations.
- Répéter l'entraînement avec plusieurs graines ou en validation croisée, et donner des intervalles de confiance.
- Masquer les zones hors poumons (et pas seulement recadrer) pour pousser le modèle à regarder le parenchyme pulmonaire.

## Remerciements

- Jeu de données : *Chest X-Ray Images (Pneumonia)*, Kaggle (Paul Mooney).
- Segmentation des poumons : bibliothèque [torchxrayvision](https://github.com/mlmed/torchxrayvision).
- Architecture DenseNet121 et poids ImageNet : `torchvision`.
