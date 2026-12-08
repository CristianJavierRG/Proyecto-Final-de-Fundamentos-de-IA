import io

import pandas as pd

from webapp.controllers.rutas import RUTA_CSV


class CargarCSV:
    def __init__(self, renderizar):
        self.renderizar = renderizar

    def procesar(self, formulario):
        if "archivo_csv" not in formulario:
            return "No se puede procesar el archivo"

        archivo = formulario.archivo_csv
        nombre_archivo = getattr(archivo, "filename", "")
        if not nombre_archivo:
            return self.renderizar(error="Selecciona un archivo CSV.")

        if not nombre_archivo.lower().endswith(".csv"):
            return self.renderizar(error="El archivo debe ser CSV.")

        contenido_byte = archivo.file.read()
        try:
            df = pd.read_csv(io.BytesIO(contenido_byte))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ):
            return self.renderizar(
                error="No se pudo leer el archivo. Verifica que sea un CSV valido."
            )

        df.to_csv(RUTA_CSV, index=False)
        return self.renderizar(nombre_archivo=nombre_archivo, df=df)
