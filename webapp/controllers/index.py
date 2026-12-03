import web
import io
import csv

import pandas as pd
import json

render = web.template.render('webapp/views', base='template')

class Index:

    def __init__(self) -> None:
        pass

    def info(self):
        ruta_archivo = f"static/csv/datos.csv"
        df = pd.read_csv(ruta_archivo)

        estadisticas = []
        for posicion, nombre in enumerate(df.columns):
            columna = df.iloc[:, posicion]
            numerica = (
                pd.api.types.is_numeric_dtype(columna.dtype)
                and not pd.api.types.is_bool_dtype(columna.dtype)
            )
            estadisticas.append({
                "nombre": str(nombre),
                "tipo": str(columna.dtype),
                "nulos": int(columna.isna().sum()),
                "maximo": self._formatear(columna.max()) if numerica else "-",
                "minimo": self._formatear(columna.min()) if numerica else "-",
                "mediana": self._formatear(columna.median()) if numerica else "-",
                "media": self._formatear(columna.mean()) if numerica else "-",
                "desviacion": self._formatear(columna.std()) if numerica else "-",
                "moda": self._calcular_moda(columna),
            })

        informacion = {
            "shape": df.shape,
            "dtype": df.dtypes,
            "filas": len(df),
            "cantidad_columnas": len(df.columns),
            "estadisticas": estadisticas,
        }

        return informacion
    
    def GET(self):
        return render.index(None, None, 0, 0, [])

    def POST(self):
        formulario = web.input(archivo_csv={})
        if 'archivo_csv' in formulario:
            archivo = formulario['archivo_csv']
            nombre_archivo = archivo.filename

            if not nombre_archivo:
                return render.index("Selecciona un archivo CSV.", None, 0, 0, [])

            if not nombre_archivo.lower().endswith(".csv"):
                return render.index("El archivo debe ser CSV.", None, 0, 0, [])

            contenido_byte = archivo.file.read()

            try:
                df = pd.read_csv(io.BytesIO(contenido_byte))
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
                return render.index(
                    "No se pudo leer el archivo. Verifica que sea un CSV valido.",
                    None,
                    0,
                    0,
                    [],
                )

            ruta_archivo = "static/csv/datos.csv"
            df.to_csv(ruta_archivo, index=False)

            csv_info = self.info()
            return render.index(
                None,
                nombre_archivo,
                csv_info["filas"],
                csv_info["cantidad_columnas"],
                csv_info["estadisticas"],
            )
        else:
            return "No se puede procesar el archivo"

    @staticmethod
    def _formatear(valor):
        return "Sin datos" if pd.isna(valor) else str(valor)

    @classmethod
    def _calcular_moda(cls, columna):
        frecuencias = columna.value_counts(dropna=True)
        if frecuencias.empty:
            return "Sin datos"

        frecuencia_maxima = frecuencias.iloc[0]
        if frecuencia_maxima == 1:
            return "Sin moda (valores unicos)"

        valores_moda = frecuencias[frecuencias == frecuencia_maxima].index
        mostrados = [cls._formatear(valor) for valor in valores_moda[:3]]
        restantes = len(valores_moda) - len(mostrados)
        resultado = ", ".join(mostrados)
        return f"{resultado} y {restantes} mas" if restantes else resultado
