@echo off
title Service Data Mining - PlantCare AI (port 8000)
echo Demarrage du service Data Mining (port 8000)...
echo Ne fermez pas cette fenetre.
cd /d C:\PlantCare_DataMining\service
"C:\PlantCare_DataMining\.venv\Scripts\python.exe" -m uvicorn main:app --port 8000
pause
