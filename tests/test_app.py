"""Tests automatiques de l'application (lancés par GitHub Actions à chaque modification)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parents[1]
IMAGES = Path(__file__).parent / "images"


@pytest.fixture(scope="module")
def app():
    """Charge app.py comme un module (Streamlit tourne alors en mode « bare »)."""
    spec = importlib.util.spec_from_file_location("app", RACINE / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_infos_modele_coherentes():
    infos = json.loads((RACINE / "model" / "infos_modele.json").read_text(encoding="utf-8"))
    assert 0 < infos["seuil"] < 1
    assert infos["img_size"] == 224
    assert infos["classes"] == ["normal", "pneumonie"]
    # garde-fou : les scores enregistrés du modèle déployé restent au niveau attendu
    meilleur = max(r["AUC"] for r in infos["resultats_test"])
    assert meilleur >= 0.98


def test_modele_se_charge(app):
    modele = app.charger_modele()
    assert not modele.training                      # mode évaluation
    assert modele.classifier[-1].out_features == 2


def test_radio_pneumonie_detectee(app):
    proba, originale, superposition = app.analyser(Image.open(IMAGES / "pneumonie.png"))
    assert proba >= app.SEUIL
    assert originale.shape == superposition.shape == (224, 224, 3)


def test_radio_normale_reconnue(app):
    proba, _, _ = app.analyser(Image.open(IMAGES / "normale.png"))
    assert proba < app.SEUIL


def test_carte_de_chaleur_valide(app):
    image = Image.open(IMAGES / "pneumonie.png").convert("RGB")
    _, carte = app.charger_gradcam().carte(app.TRANSFORM(image).unsqueeze(0))
    assert carte.shape == (7, 7)
    assert np.isfinite(carte).all() and 0 <= carte.min() and carte.max() <= 1.0 + 1e-6


def test_interface_demarre_sans_erreur():
    at = AppTest.from_file(str(RACINE / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert "pneumonie" in at.title[0].value.lower()
