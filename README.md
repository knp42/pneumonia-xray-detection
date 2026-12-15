# 🫁 Détection de la pneumonie sur radiographies thoraciques (Deep Learning + Grad-CAM)

[![Tests de l'application](https://github.com/knp42/pneumonia-xray-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/knp42/pneumonia-xray-detection/actions/workflows/ci.yml)

Un réseau de neurones convolutif (**DenseNet121**) détecte la **pneumonie** sur des radiographies thoraciques pédiatriques, et une carte **Grad-CAM** montre quelles zones de l'image ont guidé sa décision. Une application web **Streamlit** permet de l'utiliser sans écrire de code : on dépose une radio, on obtient le verdict.

## 🌐 Démo en ligne

👉 **https://detection-pneumonie.streamlit.app**

## 📊 Données

*Chest X-Ray Images (Pneumonia)* (Kaggle, Kermany et al.) : **5 856 radios** de face d'enfants de 1 à 5 ans, **3 189 patients** (4 273 pneumonies, 1 583 normales).

## 🔬 Démarche (notebook `CNN_Xray_v2.1.ipynb`)

1. **Séparation par patient** (70 / 15 / 15) avec `GroupShuffleSplit` : aucun patient n'apparaît à la fois dans l'entraînement et dans le test. Un bug d'extraction de l'identifiant patient (toutes les radios `IM-xxxx` regroupées en un seul « patient ») a été détecté et corrigé : il rendait l'évaluation trop optimiste.
2. **Prétraitement et augmentation** : rotations légères, translations, contraste. **Pas de retournement horizontal**, car la position du cœur à gauche est une information anatomique.
3. **Transfert d'apprentissage** : DenseNet121 pré-entraîné sur ImageNet.
   - Phase 1 : entraînement de la dernière couche seule (5 époques).
   - Phase 2 : affinage du dernier bloc dense avec un petit taux d'apprentissage et arrêt anticipé (10 époques).
4. **Perte pondérée** pour compenser le déséquilibre des classes.
5. **Seuil de décision** choisi sur la validation (et non sur le test) pour privilégier la sensibilité.
6. **Explicabilité** avec Grad-CAM et analyse des erreurs.

## ✅ Résultats (819 radios de patients jamais vus)

| Métrique | Valeur |
|---|---|
| Exactitude | 94,3 % |
| AUC ROC | 0,992 |
| Sensibilité (pneumonies détectées) | 93,8 % |
| Spécificité (radios normales reconnues) | 95,3 % |
| Pneumonies manquées / fausses alertes | 35 / 12 |

## ⚠️ Limites et analyse critique

- **Environ 6 % des pneumonies sont manquées**, souvent avec une forte confiance (probabilités de 0,02 à 0,22). Abaisser le seuil ne suffit pas à les rattraper.
- Sur ces erreurs, **Grad-CAM montre que le modèle regarde parfois hors des poumons** (bords de l'image, zone sous le diaphragme) : signe d'un apprentissage partiellement basé sur des « raccourcis ».
- Les données viennent d'**un seul hôpital** et concernent **des enfants** : le modèle n'est pas validé pour les adultes ni pour d'autres appareils.
- Projet pédagogique : **ne remplace pas l'interprétation d'un radiologue**.

**Pistes testées ou à tester** : recadrage sur la zone pulmonaire (testé en v3, voir ci-dessous), entraînement en plus haute résolution, modèle pré-entraîné sur des radios thoraciques plutôt que sur ImageNet.

## 🧪 Expérience v3 : recadrer les radios sur les poumons

**Hypothèse** : en v2, Grad-CAM montrait que le modèle regardait parfois hors des poumons. Si on recadre chaque radio sur la zone pulmonaire, il devrait s'appuyer davantage sur les poumons et rater moins de pneumonies.

**Méthode** (notebook `CNN_Xray_v3_recadrage_poumons.ipynb`) :
- Segmentation automatique des poumons avec un PSPNet pré-entraîné (`torchxrayvision`, jeu ChestX-Det). Seulement 0,7 % d'échecs, même sur ces radios d'enfants.
- Recadrage sur la boîte englobant les poumons (+ 5 % de marge), puis même architecture, même séparation par patient et même règle de seuil que la v2.
- Nouvelle mesure : **part de l'attention Grad-CAM qui tombe dans le masque des poumons**.

![Recadrage sur les poumons](docs/v3_recadrage_poumons.png)

**Résultats sur le même test (819 radios)** :

| | v2 (radio entière) | v3 (poumons recadrés) |
|---|---|---|
| Sensibilité | 93,8 % | **95,7 %** |
| Pneumonies manquées | 35 | **24** |
| Spécificité | **95,3 %** | 91,5 % |
| Fausses alertes | **12** | 22 |
| AUC | **0,992** | 0,982 |
| Attention Grad-CAM dans les poumons | 37 % | 42 % |

![Grad-CAM v2 vs v3](docs/v3_comparaison_gradcam.png)

**Conclusion** : l'hypothèse n'est que **partiellement confirmée**. La v3 rattrape 11 pneumonies de plus (dont des cas où son attention se concentre nettement dans le poumon atteint), mais au prix de deux fois plus de fausses alertes et d'une AUC légèrement inférieure. Le gain d'attention dans les poumons est modeste, et en partie mécanique (les poumons occupent une plus grande part de l'image recadrée).

**Choix retenu** : l'application en ligne utilise la **v2** (meilleure AUC, moins de fausses alertes, application plus légère). La v3 resterait préférable pour un usage de **dépistage**, où rater une pneumonie coûte plus cher qu'une fausse alerte.

📄 **Détail complet de l'expérience v3** (méthode, entraînement, choix du seuil, limites, reproduction) : [docs/experience_v3.md](docs/experience_v3.md)

## 📁 Structure

```
├── CNN_Xray_v2.1.ipynb                    # Notebook v2 (modèle de l'application)
├── CNN_Xray_v3_recadrage_poumons.ipynb    # Expérience v3 : segmentation + recadrage des poumons
├── docs/                                  # Figures de l'expérience v3
├── app.py                                 # Application Streamlit
├── requirements.txt                       # Dépendances de l'application (PyTorch CPU)
└── model/
    ├── pneumonie_densenet121_fp16.pt      # Poids du modèle (demi-précision, 14 Mo)
    └── infos_modele.json                  # Seuil, prétraitement et résultats du test
```

## 🚀 Lancer l'application en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 👩‍💻 Auteure

**Paulareine Kenfack**, data scientist, titulaire d'un master en biochimie clinique.


## ✅ Intégration continue (GitHub Actions)

À chaque modification poussée sur GitHub, le pipeline `.github/workflows/ci.yml` lance les tests de `tests/test_app.py` :

- le fichier `model/infos_modele.json` est cohérent (seuil, taille d'image, AUC ≥ 0,98) ;
- le modèle se charge correctement ;
- une radio de pneumonie est bien détectée et une radio normale bien reconnue (`tests/images/`) ;
- la carte Grad-CAM est valide ;
- l'interface Streamlit démarre sans erreur.

Si un changement casse le modèle ou l'application, le badge passe au rouge.

Lancer les tests en local :

```bash
pip install -r requirements-dev.txt
pytest -v
```
