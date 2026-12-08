"""
PlantCare AI - API du service Data Mining (même contrat que le service CNN)
Lancer :  uvicorn main:app --port 8000
Tester :  http://localhost:8000/docs
"""
from fastapi import FastAPI, File, UploadFile, HTTPException

from ia import analyser, CLASSES

app = FastAPI(title="PlantCare AI - Data Mining", version="1.0")

TYPES_ACCEPTES = {"image/jpeg", "image/png", "image/webp"}
TAILLE_MAX = 10 * 1024 * 1024   # 10 Mo


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(CLASSES),
            "moteur": "ACP + Régression logistique (Data Mining)"}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if image.content_type not in TYPES_ACCEPTES:
        raise HTTPException(400, "Format non supporté (JPG, PNG ou WEBP).")
    data = await image.read()
    if len(data) > TAILLE_MAX:
        raise HTTPException(413, "Image trop lourde (10 Mo maximum).")
    try:
        return analyser(data)
    except Exception:
        raise HTTPException(400, "Image illisible.")
