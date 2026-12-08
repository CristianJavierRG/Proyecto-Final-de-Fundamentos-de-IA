import math

import joblib
import pandas as pd

from webapp.controllers.rutas import RUTA_CSV, RUTA_MODELO_ENTRENADO


class Predecir:
    def __init__(self, renderizar):
        self.renderizar = renderizar

    def procesar(self, formulario):
        try:
            pipeline = joblib.load(RUTA_MODELO_ENTRENADO)
        except FileNotFoundError:
            return self.renderizar(error="Primero entrena y guarda un modelo.")

        campos = pipeline.campos_prediccion_
        valores = {}
        try:
            for campo in campos:
                entrada = getattr(formulario, f"predictor_{campo['indice']}")
                if campo["tipo"] == "numero":
                    valor = float(entrada)
                    if not math.isfinite(valor):
                        raise ValueError(f"El valor de {campo['nombre']} debe ser finito.")
                else:
                    indice_categoria = int(entrada)
                    if not 0 <= indice_categoria < len(campo["valores"]):
                        raise ValueError(
                            f"Selecciona una categoría válida para {campo['nombre']}."
                        )
                    valor = campo["valores"][indice_categoria]
                valores[campo["nombre"]] = valor
        except (AttributeError, TypeError, ValueError) as error:
            return self.renderizar(
                nombre_archivo=formulario.nombre_archivo or "datos.csv",
                df=pd.read_csv(RUTA_CSV),
                preprocesamiento_completo=True,
                error_prediccion=str(error),
                resultado_entrenamiento=pipeline.resultado_entrenamiento_,
                campos_prediccion=campos,
                modelo_entrenado=True,
            )

        entrada = pd.DataFrame([valores], columns=pipeline.predictoras_)
        try:
            prediccion = pipeline.predict(entrada)[0]
            if pipeline.tipo_modelo_ == "clasificacion":
                probabilidades = pipeline.predict_proba(entrada)[0]
                indice_clase = int(probabilidades.argmax())
                resultado = {
                    "tipo": "clasificacion",
                    "valor": str(prediccion),
                    "probabilidad": self._formatear(
                        probabilidades[indice_clase] * 100
                    ),
                }
            else:
                resultado = {
                    "tipo": "regresion",
                    "valor": self._formatear(prediccion),
                    "probabilidad": None,
                }
        except ValueError as error:
            return self.renderizar(
                nombre_archivo=formulario.nombre_archivo or "datos.csv",
                df=pd.read_csv(RUTA_CSV),
                preprocesamiento_completo=True,
                error_prediccion=f"No se pudo realizar la predicción: {error}",
                resultado_entrenamiento=pipeline.resultado_entrenamiento_,
                campos_prediccion=campos,
                modelo_entrenado=True,
            )

        return self.renderizar(
            nombre_archivo=formulario.nombre_archivo or "datos.csv",
            df=pd.read_csv(RUTA_CSV),
            preprocesamiento_completo=True,
            resultado_entrenamiento=pipeline.resultado_entrenamiento_,
            campos_prediccion=campos,
            modelo_entrenado=True,
            resultado_prediccion=resultado,
        )

    def _formatear(self, valor):
        return "Sin datos" if pd.isna(valor) else str(valor)
