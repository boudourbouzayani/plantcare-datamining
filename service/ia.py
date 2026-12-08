"""
PlantCare AI - Service Data Mining
Prétraitement + caractéristiques (couleur, texture) -> ACP -> Régression logistique.
Renvoie le même format JSON que le service CNN : le backend et le frontend ne changent pas.
"""
import base64
from pathlib import Path

import cv2
import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent          # C:\PlantCare_DataMining
modele = joblib.load(BASE / "models" / "modele_dm.joblib")
CLASSES = list(modele.classes_)
SEUIL_CONFIANCE = 0.60


def caracteristiques(img):
    """Exactement les mêmes 45 caractéristiques que dans le notebook."""
    img = cv2.resize(img, (128, 128))
    img = cv2.medianBlur(img, 3)                      # filtrage du bruit
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    hist = np.concatenate([h / h.sum(), s / s.sum(), v / v.sum()])

    stats = np.concatenate([hsv.reshape(-1, 3).mean(0), hsv.reshape(-1, 3).std(0)])

    H, S = hsv[..., 0], hsv[..., 1]
    feuille = S > 40
    n = max(feuille.sum(), 1)
    vert = ((H >= 35) & (H <= 85) & feuille).sum() / n
    jaune = ((H >= 20) & (H < 35) & feuille).sum() / n
    brun = ((H >= 5) & (H < 20) & feuille).sum() / n

    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    nettete = cv2.Laplacian(gris, cv2.CV_64F).var()
    contours = (cv2.Canny(gris, 100, 200) > 0).mean()

    return np.concatenate([hist, stats, [vert, jaune, brun, nettete, contours]])


def carte_symptomes(img):
    """Image 256x256 avec les zones brunes (rouge) et jaunes (orange) mises en évidence."""
    img = cv2.resize(img, (256, 256))
    hsv = cv2.cvtColor(cv2.medianBlur(img, 3), cv2.COLOR_BGR2HSV)
    H, S = hsv[..., 0], hsv[..., 1]
    feuille = S > 40
    brun = (H >= 5) & (H < 20) & feuille
    jaune = (H >= 20) & (H < 35) & feuille

    couleur = img.copy()
    couleur[brun] = (0, 0, 255)       # rouge (BGR)
    couleur[jaune] = (0, 165, 255)    # orange (BGR)
    sortie = cv2.addWeighted(couleur, 0.55, img, 0.45, 0)

    ok, png = cv2.imencode(".png", sortie)
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")


def _decouper(nom_classe):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')"""
    plante, maladie = nom_classe.split("___")
    return plante.replace("_", " ").replace(",", "").strip(), maladie.replace("_", " ").strip()


def analyser(data: bytes) -> dict:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible")

    # Recadrage carré au centre (comme les images du dataset)
    h, w = img.shape[:2]
    c = min(h, w)
    img = img[(h - c) // 2:(h - c) // 2 + c, (w - c) // 2:(w - c) // 2 + c]

    probs = modele.predict_proba(caracteristiques(img)[None, :])[0]
    ordre = probs.argsort()[::-1][:3]
    nom = CLASSES[ordre[0]]
    plante, maladie = _decouper(nom)
    sain = maladie.lower() == "healthy"
    confiance = float(probs[ordre[0]])

    return {
        "classe": nom,
        "plante": plante,
        "maladie": None if sain else maladie,
        "sain": sain,
        "confiance": round(confiance, 4),
        "fiable": confiance >= SEUIL_CONFIANCE,
        "top3": [{"classe": CLASSES[i], "confiance": round(float(probs[i]), 4)} for i in ordre],
        "gradcam": carte_symptomes(img),
    }
