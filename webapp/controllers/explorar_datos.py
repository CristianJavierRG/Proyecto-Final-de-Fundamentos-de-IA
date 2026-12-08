import pandas as pd

from webapp.controllers.rutas import RUTA_CSV


class ExplorarDatos:
    def info(self, df=None):
        if df is None:
            df = pd.read_csv(RUTA_CSV)

        estadisticas = []
        for posicion, nombre in enumerate(df.columns):
            columna = df.iloc[:, posicion]
            moda = columna.mode()
            if moda.empty:
                moda_texto = "Sin datos"
            elif columna.nunique() == columna.count():
                moda_texto = "Sin moda (valores unicos)"
            else:
                moda_texto = ", ".join(moda.astype(str))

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

        return {
            "shape": df.shape,
            "dtype": df.dtypes,
            "filas": len(df),
            "cantidad_columnas": len(df.columns),
            "estadisticas": estadisticas,
        }

    def _formatear(self, valor):
        return "Sin datos" if pd.isna(valor) else str(valor)
