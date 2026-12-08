import numpy as np
import pandas as pd
import matplotlib.pyplot as pit
import seaborn as sns

import math
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Cargar y describir el Dataset

df = pd.read_csv("casas.csv")

print("Resumen estatico")
print(df.describe())
print(df.info())

# 2. Graficar los datos para observar la distribucion

pit.figure(figsize=(8,8))
sns.scatterplot(data=df,x="metros_cuadrados",y="precio",color="blue",alpha=0.7)
pit.title("Relacion Entre Metros Cuadrados y Precio")
pit.xlabel("Metros Cuadrados")
pit.ylabel("Precio en Millones de Pesos ")
pit.grid(True)
pit.savefig("grafic.png")
# pit.show()

# 3. Seleccionar las caracteristicas

X = df[["metros_cuadrados"]]
y = df["precio"]

# 4. Dividir los datos en Train y Test

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=123)
print("Datos de entrenamiento")
print(f"Datos totales: {len(X)}") # 100
print(f"Datos Prueba: {len(X_train)}") # 80
print(f"Datos Prueba: {len(X_test)}") # 20

print(f"Primeros 5 datos de entrenamiento: {X_train.head()}")
print(f"Primeros 5 datos de prueba: {X_test.head()}")

# 5. Entrenamiento del Modelo

modelo = LinearRegression()

modelo.fit(X_train, y_train)

print(f"Pendiente {modelo.coef_[0]:.2f}")
print(f"Interseccion {modelo.intercept_:.2f}")

# 6. Realizar predicciones

y_pred = modelo.predict(X_test)

comparativa = pd.DataFrame({"Real":y_test,"Predicho":y_pred})
print(comparativa.head())

# 7. Evaulacion del modelo

mse = mean_squared_error(y_test, y_pred)
rmse = math.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print(f"Error cuadratico medio (MSE): {mse:.2f}")
print(f"Raiz del error cuadratico medio (RMSE): {rmse:.2f}")
print(f"Coeficiente de determinacion (R2): {r2:.2f}")

# 8. Visualizar los resultados

pit.figure(figsize=(8,8))
pit.scatter(X_test,y_test, color="red", label="Datos Reales (test)", alpha=0.7)
pit.plot(X_test, y_pred, color="green", linewidth=2, label="Linea de Regresion")
pit.title("Regresion Lenial: Prediccion de Precios")
pit.xlabel("Metros Cuadrados")
pit.ylabel("Precio en Millones de Pesos ")
pit.grid(True)
pit.savefig("predicciones.png")
# pit.show()

# 9. Exportar el modelo

nombre_modelo = "preio_casas.pkl"

joblib.dump(modelo, nombre_modelo)

# 10. Cargar y Usar el modelo

modelo_cargado =joblib.load(nombre_modelo)

# 175 - 2.56
# 150 - 2.3

nuevas_casas = pd.DataFrame(
    {
        "metros_cuadrados":[175,150]
    }
)

nuevos_precios = modelo_cargado.predict(nuevas_casas)

print(nuevos_precios)