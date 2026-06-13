# Predictor de emisiones de CO2

Aplicacion web en Flask que usa un modelo de regresion lineal entrenado con `FuelConsumption.csv`.

## Ejecutar localmente

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Abre `http://127.0.0.1:5000`.

## Desplegar en Render

1. Sube este proyecto a un repositorio de GitHub.
2. En Render crea un nuevo **Web Service** conectado a ese repositorio.
3. Render puede leer `render.yaml` automaticamente.
4. Si lo configuras manualmente, usa:
   - Build command: `pip install -r requirements.txt && python train_model.py`
   - Start command: `gunicorn app:app`

La app entrena/exporta el modelo durante el build y despues lo carga desde `model/co2_model.joblib`.
