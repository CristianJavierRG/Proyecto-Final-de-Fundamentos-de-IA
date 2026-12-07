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
            moda = columna.mode()
            if moda.empty:
                moda_texto = "Sin datos"
            elif columna.nunique() == columna.count():
                moda_texto = "Sin moda (valores unicos)"
            else:
                moda_texto = ", ".join(moda.iloc[:3].astype(str))
                if len(moda) > 3:
                    moda_texto += f" y {len(moda) - 3} mas"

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
                "moda": moda_texto,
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
        return render.index(None, None, 0, 0, [], [], [])

    def POST(self):
        formulario = web.input(archivo_csv={})
        if 'archivo_csv' in formulario:
            archivo = formulario['archivo_csv']
            nombre_archivo = archivo.filename

            if not nombre_archivo:
                return render.index("Selecciona un archivo CSV.", None, 0, 0, [], [], [])

            if not nombre_archivo.lower().endswith(".csv"):
                return render.index("El archivo debe ser CSV.", None, 0, 0, [], [], [])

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
                    [],
                    [],
                )

            encabezados = df.columns.astype(str).tolist()
            registros = df.head(5).astype(object).fillna("").astype(str).values.tolist()

            ruta_archivo = "static/csv/datos.csv"
            df.to_csv(ruta_archivo, index=False)

            csv_info = self.info()
            return render.index(
                None,
                nombre_archivo,
                csv_info["filas"],
                csv_info["cantidad_columnas"],
                csv_info["estadisticas"],
                encabezados,
                registros,
            )
        else:
            return "No se puede procesar el archivo"

    def _formatear(self, valor):
        return "Sin datos" if pd.isna(valor) else str(valor)
