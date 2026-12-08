import math

import joblib
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from webapp.controllers.rutas import (
    RUTA_CSV,
    RUTA_CSV_PREPROCESADO,
    RUTA_DATASET_PREPROCESADO,
)


class Preprocesar:
    def __init__(self, renderizar):
        self.renderizar = renderizar

    def procesar(self, formulario):
        nombre_archivo = formulario.nombre_archivo or "datos.csv"
        try:
            df = pd.read_csv(RUTA_CSV)
        except FileNotFoundError:
            return self.renderizar(error="Primero carga un archivo CSV.")

        predictoras = formulario.predictoras or []
        if isinstance(predictoras, str):
            predictoras = [predictoras]
        predictoras = list(dict.fromkeys(predictoras))
        objetivo = formulario.objetivo

        if not predictoras or not objetivo:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                error_preprocesamiento=(
                    "Debe seleccionar al menos una variable independiente "
                    "(X) y una variable objetivo (y)"
                ),
            )
        if any(columna not in df.columns for columna in predictoras + [objetivo]):
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                error_preprocesamiento="Las columnas seleccionadas no pertenecen al dataset.",
            )
        if objetivo in predictoras:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                error_preprocesamiento=(
                    "La variable objetivo no puede ser una variable predictora."
                ),
            )

        if formulario.escalado not in {"estandar", "minmax"}:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                error_preprocesamiento="Selecciona un método de escalado válido.",
            )

        if formulario.escalado == "minmax":
            try:
                rango_minimo = float(formulario.rango_minimo)
                rango_maximo = float(formulario.rango_maximo)
            except (TypeError, ValueError):
                return self.renderizar(
                    nombre_archivo=nombre_archivo,
                    df=df,
                    error_preprocesamiento="El rango Min-Max debe contener números válidos.",
                )
            if (
                not math.isfinite(rango_minimo)
                or not math.isfinite(rango_maximo)
                or rango_minimo >= rango_maximo
            ):
                return self.renderizar(
                    nombre_archivo=nombre_archivo,
                    df=df,
                    error_preprocesamiento=(
                        "El valor mínimo del rango debe ser menor que el máximo."
                    ),
                )
            escalador = MinMaxScaler(feature_range=(rango_minimo, rango_maximo))
        else:
            escalador = StandardScaler()

        try:
            dataset = self._transformar_datos(df, predictoras, objetivo, escalador)
        except (TypeError, ValueError) as error:
            return self.renderizar(
                nombre_archivo=nombre_archivo,
                df=df,
                error_preprocesamiento=f"No se pudo transformar el dataset: {error}",
            )

        dataset.to_csv(RUTA_CSV_PREPROCESADO, index=False)
        joblib.dump(dataset, RUTA_DATASET_PREPROCESADO)
        return self.renderizar(
            nombre_archivo=nombre_archivo,
            df=df,
            preprocesamiento_completo=True,
        )

    def _transformar_datos(self, df, predictoras, objetivo, escalador):
        columnas_numericas = [
            columna for columna in predictoras
            if pd.api.types.is_numeric_dtype(df[columna].dtype)
            and not pd.api.types.is_bool_dtype(df[columna].dtype)
        ]
        columnas_categoricas = [
            columna for columna in predictoras if columna not in columnas_numericas
        ]

        transformadores = []
        if columnas_numericas:
            transformadores.append((
                "numericas",
                Pipeline([
                    ("imputacion", SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    )),
                    ("escalado", escalador),
                ]),
                columnas_numericas,
            ))
        if columnas_categoricas:
            transformadores.append((
                "categoricas",
                Pipeline([
                    ("imputacion", SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    )),
                    ("codificacion", OneHotEncoder(handle_unknown="ignore")),
                ]),
                columnas_categoricas,
            ))

        transformador = ColumnTransformer(transformadores)
        valores_transformados = transformador.fit_transform(df[predictoras])
        nombres_transformados = transformador.get_feature_names_out()
        if sparse.issparse(valores_transformados):
            dataset = pd.DataFrame.sparse.from_spmatrix(
                valores_transformados,
                index=df.index,
                columns=nombres_transformados,
            )
        else:
            dataset = pd.DataFrame(
                valores_transformados,
                index=df.index,
                columns=nombres_transformados,
            )

        nombre_objetivo = objetivo
        if nombre_objetivo in dataset.columns:
            nombre_objetivo = f"objetivo__{objetivo}"
        dataset[nombre_objetivo] = df[objetivo]
        dataset.attrs["transformador"] = transformador
        dataset.attrs["predictoras"] = predictoras
        dataset.attrs["objetivo"] = objetivo
        return dataset
