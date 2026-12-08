import math
from pathlib import Path

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from webapp.controllers.rutas import (
    RUTA_CSV,
    RUTA_DATASET_PREPROCESADO,
    RUTA_GRAFICO_MODELO,
    RUTA_MODELO_ENTRENADO,
)


class Entrenar:
    def __init__(self, renderizar):
        self.renderizar = renderizar

    def procesar(self, formulario):
        nombre_archivo = formulario.nombre_archivo or "datos.csv"
        try:
            df = pd.read_csv(RUTA_CSV)
            dataset = joblib.load(RUTA_DATASET_PREPROCESADO)
        except FileNotFoundError:
            return self.renderizar(
                error="Primero aplica el preprocesamiento al dataset.",
            )

        tipo_modelo = formulario.tipo_modelo
        if tipo_modelo not in {"regresion", "clasificacion"}:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento="Selecciona un tipo de modelo válido.",
            )

        try:
            porcentaje = int(formulario.porcentaje_entrenamiento)
            semilla = int(formulario.semilla)
        except (TypeError, ValueError):
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento="El porcentaje y la semilla deben ser números enteros.",
            )
        if not 1 <= porcentaje <= 99:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento="El porcentaje de entrenamiento debe estar entre 1 y 99.",
            )
        if not 0 <= semilla <= 2**32 - 1:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento="La semilla debe estar entre 0 y 4294967295.",
            )

        predictoras = dataset.attrs.get("predictoras", [])
        objetivo = dataset.attrs.get("objetivo")
        transformador_base = dataset.attrs.get("transformador")
        if not predictoras or not objetivo or transformador_base is None:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento="Vuelve a aplicar el preprocesamiento antes de entrenar.",
            )

        y = df[objetivo]
        if tipo_modelo == "regresion":
            if (
                not pd.api.types.is_numeric_dtype(y.dtype)
                or pd.api.types.is_bool_dtype(y.dtype)
            ):
                return self.renderizar(
                    nombre_archivo=nombre_archivo,
                    df=df,
                    preprocesamiento_completo=True,
                    error_entrenamiento=(
                        "La regresión requiere una variable objetivo numérica."
                    ),
                )
            y = pd.to_numeric(y, errors="coerce")

        filas_validas = y.notna()
        X = df.loc[filas_validas, predictoras]
        y = y.loc[filas_validas]
        if tipo_modelo == "clasificacion":
            y = y.astype(str)
        if len(y) < 2:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento="Se necesitan al menos dos registros con objetivo válido.",
            )

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=1 - porcentaje / 100,
                random_state=semilla,
                stratify=y if tipo_modelo == "clasificacion" else None,
            )
            transformador = clone(transformador_base)
            modelo = (
                LinearRegression()
                if tipo_modelo == "regresion"
                else LogisticRegression(max_iter=1000)
            )
            pipeline = Pipeline([
                ("preprocesador", transformador),
                ("estimador", modelo),
            ])
            pipeline.fit(X_train, y_train)
            predicciones = pipeline.predict(X_test)
        except ValueError as error:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento=f"No se pudo entrenar el modelo: {error}",
            )

        if tipo_modelo == "regresion":
            error_cuadratico = mean_squared_error(y_test, predicciones)
            metricas = {
                "MAE": self._formatear(mean_absolute_error(y_test, predicciones)),
                "MSE": self._formatear(error_cuadratico),
                "RMSE": self._formatear(math.sqrt(error_cuadratico)),
                "R²": self._formatear(r2_score(y_test, predicciones))
                if len(y_test) > 1 else "Sin datos (se requiere más de una fila de prueba)",
            }
            nombre_algoritmo = "Regresión Lineal"
        else:
            metricas = {
                "Exactitud": self._formatear(accuracy_score(y_test, predicciones)),
                "Precisión": self._formatear(
                    precision_score(y_test, predicciones, average="weighted", zero_division=0)
                ),
                "Recall": self._formatear(
                    recall_score(y_test, predicciones, average="weighted", zero_division=0)
                ),
                "F1-Score": self._formatear(
                    f1_score(y_test, predicciones, average="weighted", zero_division=0)
                ),
            }
            nombre_algoritmo = "Regresión Logística"

        try:
            self._guardar_grafico(tipo_modelo, y_test, predicciones)
            campos_prediccion = self._crear_campos_prediccion(df, predictoras)
            pipeline.tipo_modelo_ = tipo_modelo
            pipeline.objetivo_ = objetivo
            pipeline.predictoras_ = predictoras
            pipeline.campos_prediccion_ = campos_prediccion
            pipeline.resultado_entrenamiento_ = {
                "algoritmo": nombre_algoritmo,
                "filas_entrenamiento": len(y_train),
                "filas_prueba": len(y_test),
                "porcentaje_entrenamiento": porcentaje,
                "porcentaje_prueba": 100 - porcentaje,
                "semilla": semilla,
                "metricas": metricas,
            }
            Path(RUTA_MODELO_ENTRENADO).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, RUTA_MODELO_ENTRENADO)
        except (OSError, ValueError) as error:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                preprocesamiento_completo=True,
                error_entrenamiento=f"No se pudo guardar el modelo: {error}",
            )

        return self.renderizar(
            nombre_archivo=nombre_archivo,
            df=df,
            preprocesamiento_completo=True,
            resultado_entrenamiento=pipeline.resultado_entrenamiento_,
            campos_prediccion=campos_prediccion,
            modelo_entrenado=True,
        )

    def _guardar_grafico(self, tipo_modelo, valores_reales, predicciones):
        Path(RUTA_GRAFICO_MODELO).parent.mkdir(parents=True, exist_ok=True)
        figura, eje = plt.subplots(figsize=(7, 5))
        try:
            if tipo_modelo == "regresion":
                eje.scatter(valores_reales, predicciones, alpha=0.7, color="#0078d4")
                minimo = min(valores_reales.min(), predicciones.min())
                maximo = max(valores_reales.max(), predicciones.max())
                eje.plot(
                    [minimo, maximo],
                    [minimo, maximo],
                    linestyle="--",
                    color="#d13438",
                    label="Predicción ideal",
                )
                eje.set_xlabel("Valores reales")
                eje.set_ylabel("Valores predichos")
                eje.set_title("Regresión: valores reales vs. predichos")
                eje.legend()
            else:
                ConfusionMatrixDisplay.from_predictions(
                    valores_reales,
                    predicciones,
                    cmap="Blues",
                    ax=eje,
                    xticks_rotation="vertical",
                )
                eje.set_title("Matriz de confusión")

            figura.tight_layout()
            figura.savefig(RUTA_GRAFICO_MODELO, dpi=120)
        finally:
            plt.close(figura)

    def _crear_campos_prediccion(self, df, predictoras):
        campos = []
        for indice, nombre in enumerate(predictoras):
            columna = df[nombre]
            numerica = (
                pd.api.types.is_numeric_dtype(columna.dtype)
                and not pd.api.types.is_bool_dtype(columna.dtype)
            )
            valores = [] if numerica else columna.dropna().unique().tolist()
            categorias = [str(valor) for valor in valores]
            if not numerica and not valores:
                valores = [None]
                categorias = ["(sin valores observados)"]
            campos.append({
                "indice": indice,
                "nombre": str(nombre),
                "tipo": "numero" if numerica else "categoria",
                "valores": valores,
                "categorias": categorias,
            })
        return campos

    def _formatear(self, valor):
        return "Sin datos" if pd.isna(valor) else str(valor)
