# Proyecto 6: Clasificación de Prioridad de Envíos (Aprendizaje Supervisado)
**PUCE Ibarra — Inteligencia Artificial y Machine Learning**

Sistema web Full-Stack que clasifica envíos en **Normal (0)** o **Express (1)** según el peso (kg) y la distancia (km), comparando **Regresión Logística** y **Máquinas de Soporte Vectorial (SVM)**.

## Estructura del Proyecto
- `backend/`: API REST en Python (Flask + Scikit-Learn) con simulación de dataset ($m=300$), validación cruzada (`GridSearchCV`) y generación de fronteras de decisión.
- `frontend/`: Interfaz web interactiva desarrollada en React (Vite) y Bootstrap 5.3.

## Ejecución Local
1. **Backend:** `cd backend` -> `pip install -r requirements.txt` -> `python api.py`
2. **Frontend:** `cd frontend` -> `npm install` -> `npm run dev`