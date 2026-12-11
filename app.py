"""Application web : détection de la pneumonie sur une radiographie thoracique.

On dépose une radio, le modèle (DenseNet121 affiné) donne son verdict et une carte
Grad-CAM montre les zones de l'image qui ont le plus pesé dans la décision.
Aucune connaissance en programmation n'est nécessaire.
"""
import json
import types
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms

DOSSIER = Path(__file__).parent
INFOS = json.loads((DOSSIER / "model" / "infos_modele.json").read_text(encoding="utf-8"))
SEUIL = float(INFOS["seuil"])
IMG_SIZE = int(INFOS["img_size"])
TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(INFOS["moyenne"], INFOS["ecart"]),
])

st.set_page_config(page_title="Détection de la pneumonie", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_modele():
    modele = models.densenet121(weights=None)
    modele.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(modele.classifier.in_features, 2))
    etat = torch.load(DOSSIER / "model" / "pneumonie_densenet121_fp16.pt", map_location="cpu")
    modele.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in etat.items()})
    modele.eval()
    return modele


class GradCAM:
    """Carte de chaleur : quelles zones de la radio poussent le modèle vers « pneumonie » ?"""

    def __init__(self, modele):
        self.modele = modele
        self.activations = None
        self.gradients = None
        couche = modele.features.norm5
        couche.register_forward_hook(lambda m, i, o: setattr(self, "activations", o.detach()))
        couche.register_full_backward_hook(lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def carte(self, tenseur):
        forward_origine = self.modele.forward

        def forward_sans_inplace(self_model, x):  # le ReLU « inplace » de DenseNet gêne Grad-CAM
            out = F.relu(self_model.features(x), inplace=False)
            return self_model.classifier(torch.flatten(F.adaptive_avg_pool2d(out, (1, 1)), 1))

        self.modele.forward = types.MethodType(forward_sans_inplace, self.modele)
        try:
            self.modele.zero_grad()
            sortie = self.modele(tenseur.requires_grad_(True))
            proba = torch.softmax(sortie, dim=1)[0, 1].item()
            sortie[0, 1].backward()
            poids = self.gradients.mean(dim=(2, 3), keepdim=True)
            carte = torch.relu((poids * self.activations).sum(dim=1)).squeeze()
            carte = (carte / (carte.max() + 1e-8)).numpy()
        finally:
            self.modele.forward = forward_origine
        return proba, carte


@st.cache_resource
def charger_gradcam():
    return GradCAM(charger_modele())


def analyser(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    proba, carte = charger_gradcam().carte(TRANSFORM(image).unsqueeze(0))
    originale = np.array(image.resize((IMG_SIZE, IMG_SIZE)))
    carte = cv2.resize(carte, (IMG_SIZE, IMG_SIZE))
    chaleur = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * carte), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    superposition = np.uint8(0.6 * originale + 0.4 * chaleur)
    return proba, originale, superposition


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
st.title("🫁 Détection de la pneumonie sur radiographie thoracique")
st.markdown(
    "Déposez une **radiographie thoracique de face** (JPEG ou PNG). Le modèle indique s'il détecte "
    "des signes de **pneumonie** et montre, en couleur, les zones de l'image qui ont guidé sa décision."
)
st.warning("⚠️ Outil pédagogique : il ne remplace en aucun cas l'interprétation d'un radiologue ou d'un médecin.")

onglet_analyse, onglet_info = st.tabs(["🩻 Analyser une radio", "ℹ️ À propos du modèle"])

with onglet_analyse:
    fichiers = st.file_uploader(
        "Déposez une ou plusieurs radios", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )
    st.caption(
        "ℹ️ Le modèle n'a vu que des radios thoraciques de face. Sur une autre image (photo, scanner, "
        "radio d'un autre organe…), son résultat n'a aucun sens."
    )
    if not fichiers:
        st.info("👆 Ajoutez une image pour lancer l'analyse.")
    for fichier in fichiers or []:
        try:
            image = Image.open(fichier)
        except Exception:
            st.error(f"« {fichier.name} » n'est pas une image lisible.")
            continue
        with st.spinner(f"Analyse de {fichier.name}…"):
            proba, originale, superposition = analyser(image)

        st.divider()
        st.subheader(fichier.name)
        col_res, col_img1, col_img2 = st.columns([1.2, 1, 1])
        with col_res:
            if proba >= SEUIL:
                st.error(f"### 🔴 Signes de **PNEUMONIE** détectés\nProbabilité : **{proba:.0%}**")
            else:
                st.success(f"### 🟢 Pas de signe de pneumonie\nProbabilité de pneumonie : **{proba:.0%}**")
            st.progress(min(int(round(proba * 100)), 100), text=f"Probabilité de pneumonie : {proba:.1%}")
            st.caption(f"Seuil de décision : {SEUIL:.2f}")
        col_img1.image(originale, caption="Radio", use_container_width=True)
        col_img2.image(superposition, caption="Zones qui évoquent une pneumonie (rouge = fort)",
                       use_container_width=True)
        with st.expander("Comment lire la carte de chaleur ?"):
            st.markdown(
                "Les zones **rouges et jaunes** sont celles qui poussent le modèle vers « pneumonie ». "
                "Une carte fiable se concentre **dans les poumons**. Si elle s'allume surtout sur les bords "
                "de l'image, une étiquette ou sous le diaphragme, le résultat est à prendre avec prudence."
            )

with onglet_info:
    res = {r["Évaluation"]: r for r in INFOS["resultats_test"]}["Test, seuil ajusté"]
    st.subheader("Le modèle")
    st.markdown(
        f"""
- **Données** : *Chest X-Ray Images (Pneumonia)*, 5 856 radios pédiatriques de face, **3 189 patients**.
  Séparation 70 / 15 / 15 **par patient** : aucun patient n'est à la fois dans l'entraînement et dans le test.
- **Modèle** : DenseNet121 pré-entraîné sur ImageNet, affiné en deux phases (dernière couche, puis dernier bloc),
  avec une perte pondérée pour compenser le déséquilibre des classes.
- **Explicabilité** : Grad-CAM sur la dernière couche convolutive.
"""
    )
    st.subheader("Performances sur 819 radios jamais vues")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exactitude", f"{res['Exactitude']:.1%}")
    c2.metric("AUC", f"{res['AUC']:.3f}")
    c3.metric("Pneumonies détectées (sensibilité)", f"{res['Sensibilité']:.1%}")
    c4.metric("Radios normales reconnues (spécificité)", f"{res['Spécificité']:.1%}")
    st.subheader("Limites connues")
    st.markdown(
        f"""
- Environ **6 % des pneumonies sont manquées** ({res['Pneumonies ratées (FN)']} sur 561 dans le test), souvent avec
  une forte confiance : sur ces radios, la carte Grad-CAM montre que le modèle regarde parfois **hors des poumons**.
- Le modèle a été entraîné sur des radios **d'enfants** provenant d'un seul hôpital : il n'est pas validé
  pour les adultes ni pour d'autres appareils de radiologie.
- Il distingue seulement « normal » et « pneumonie » : il ne reconnaît pas les autres maladies pulmonaires.

Code source : [github.com/knp42/pneumonia-xray-detection](https://github.com/knp42/pneumonia-xray-detection)

Réalisé par **Paulareine Kenfack**.
"""
    )
