from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib

app = FastAPI(
    title="API Prediccion de Tiempo de Entrega",
    description="API que utiliza un modelo de Machine Learning",
    version="1.0"
)

# Ruta del modelo junto a este archivo: funciona aunque uvicorn se inicie desde otra carpeta
RUTA_MODELO = Path(__file__).parent / "modelo_tiempo.pkl"
modelo = joblib.load(RUTA_MODELO)
print("Modelo entrenado cargado correctamente")

class DatosEntrada(BaseModel):
    distancia: float = Field(ge=0, description="Distancia del pedido en kilometros")

@app.get("/")
def inicio():
    return {"mensaje": "API de prediccion funcionando"}

@app.post("/predecir")
def predecir(datos: DatosEntrada):
    # Mismo nombre de columna que en el entrenamiento (taller_lineal_1.py)
    entrada = pd.DataFrame({"distancia": [datos.distancia]})
    prediccion = modelo.predict(entrada)[0]
    return {
        "distancia_km": datos.distancia,
        "tiempo_estimado_min": round(float(prediccion), 2)
    }
