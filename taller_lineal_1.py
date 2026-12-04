# Ejercicio 1: Prediccion del tiempo de entrega

#Importamos las bibliotecas necesarias
import pandas as pd # para manejar los datos en tablas
import joblib
import matplotlib.pyplot as plt # para graficar
from sklearn.linear_model import LinearRegression # para crear el modelo de regresion lineal
from sklearn.metrics import r2_score # para evaluar el modelo

#Actividad 2: crear el conjunto de datos
datos = {
    "distancia": [2, 4, 6, 8, 10, 12, 14, 16], # distancia en kilometros(variable x)
    "tiempo": [12, 18, 25, 30, 38, 43, 50, 55], # tiempo en minutos
    }

df = pd.DataFrame(datos) # creamos un dataframe con los datos
print("DATOS HISTORICOS")
print(df)

# actividad 1: identificar variables
X = df[["distancia"]] # variable independiente (distancia)
y = df["tiempo"] # variable dependiente (tiempo)

#actividad 4: entrenar el modelo
modelo = LinearRegression() # creamos el modelo de regresion lineal(Aun no ha aprendido nada)
modelo.fit(X, y) #entrenamos: calcula la pendiente y el intercepto

#Actividad 5: ecuacion de la recta
m = modelo.coef_[0] # pendiente: minutos que aumenta por cada kilometro adicional
b = modelo.intercept_ # intercepto: tiempo de entrega cuando la distancia es 0

print("\nRESULTADOS DEL ENTRENAMIENTO")
print(f"Pendiente (m): {m:.4f} minutos/km")
print(f"Intercepto (b): {b:.4f} minutos")
print(f"Ecuacion:  tiempo = {m:.4f} * distancia + {b:.4f}")


# ----------------------------------------------
# Actividad 6: Evaluar el modelo con R²
# ----------------------------------------------
y_pred = modelo.predict(X)       # Predicciones del modelo para los datos de entrenamiento
r2 = r2_score(y, y_pred)         # Comparamos valores reales (y) con predichos (y_pred)
print(f"\nR²: {r2:.4f}")

# ----------------------------------------------
# Actividad 7: Predecir para 20 km
# ----------------------------------------------
nuevo_pedido = pd.DataFrame({"distancia": [20]})  # Mismo nombre de columna que en el entrenamiento
prediccion = modelo.predict(nuevo_pedido)         # Usamos lo aprendido, sin reentrenar
print(f"\nTiempo estimado para 20 km: {prediccion[0]:.2f} minutos")

# ----------------------------------------------
# Actividad 3: diagrama de dispersion (datos reales + recta de regresión)
# Se grafica al final porque la recta necesita el modelo ya entrenado
# ----------------------------------------------
plt.scatter(
    X["distancia"], 
    y, 
    color="blue", 
    label="Datos reales"
    )
plt.plot(
    X["distancia"],
    y_pred, 
    color="red", 
    label="Línea de regresión"
    )

plt.xlabel("Distancia (km)")
plt.ylabel("Tiempo de entrega (minutos)")
plt.title("Regresión lineal: distancia y tiempo de entrega")
plt.legend()
plt.grid()
plt.show()

joblib.dump(modelo, "modelo_tiempo.pkl")
print("\nModelo guardado como modelo_tiempo.pkl")

# Pregunta de análisis: ¿Cómo influye la distancia recorrida en el tiempo de entrega?
# La distancia influye de forma directa y casi lineal: por cada kilómetro adicional,
# el tiempo de entrega aumenta en promedio unos 3.11 minutos. El R² de 0.998 indica que
# la distancia explica casi toda la variación del tiempo. El intercepto (≈ 5.86 min)
# representa un tiempo base (preparación, salida, etc.). Como el modelo se evaluó con los
# mismos datos con que se entrenó, el R² describe el ajuste, no el desempeño con datos nuevos.