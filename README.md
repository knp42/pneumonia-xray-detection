# 🫁 Détection de la pneumonie sur radiographies thoraciques (Deep Learning + Grad-CAM)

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

**Pistes pour la version 3** : recadrage des images sur la zone pulmonaire, entraînement en plus haute résolution, augmentation renforcée.

## 📁 Structure

```
├── CNN_Xray_v2.1.ipynb                    # Notebook complet (entraînement, évaluation, Grad-CAM)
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
