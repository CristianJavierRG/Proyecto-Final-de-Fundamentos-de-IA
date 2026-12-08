import web

from webapp.controllers.cargar_csv import CargarCSV
from webapp.controllers.entrenar import Entrenar
from webapp.controllers.explorar_datos import ExplorarDatos
from webapp.controllers.predecir import Predecir
from webapp.controllers.preprocesar import Preprocesar

render = web.template.render("webapp/views", base="template")


class Index:
    def __init__(self) -> None:
        self.explorador = ExplorarDatos()
        self.cargador = CargarCSV(self._render)
        self.preprocesador = Preprocesar(self._render)
        self.entrenador = Entrenar(self._render)
        self.predictor = Predecir(self._render)

    def info(self, df=None):
        return self.explorador.info(df)

    def GET(self):
        return self._render()

    def POST(self):
        formulario = web.input(
            archivo_csv={},
            accion="",
            predictoras=[],
            objetivo="",
            escalado="estandar",
            rango_minimo="0",
            rango_maximo="1",
            nombre_archivo="",
            tipo_modelo="regresion",
            porcentaje_entrenamiento="80",
            semilla="123",
        )
        if formulario.accion == "preprocesar":
            return self.preprocesador.procesar(formulario)
        if formulario.accion == "entrenar":
            return self.entrenador.procesar(formulario)
        if formulario.accion == "predecir":
            return self.predictor.procesar(formulario)

        return self.cargador.procesar(formulario)

    def _render(
        self,
        error=None,
        nombre_archivo=None,
        df=None,
        error_preprocesamiento=None,
        preprocesamiento_completo=False,
        error_entrenamiento=None,
        resultado_entrenamiento=None,
        error_prediccion=None,
        resultado_prediccion=None,
        campos_prediccion=None,
        modelo_entrenado=False,
    ):
        filas = 0
        cantidad_columnas = 0
        estadisticas = []
        encabezados = []
        registros = []
        if nombre_archivo is not None and df is not None:
            informacion = self.explorador.info(df)
            filas = informacion["filas"]
            cantidad_columnas = informacion["cantidad_columnas"]
            estadisticas = informacion["estadisticas"]
            encabezados = df.columns.astype(str).tolist()
            registros = df.head(5).astype(object).fillna("").astype(str).values.tolist()
        else:
            nombre_archivo = None

        return render.index(
            error,
            nombre_archivo,
            filas,
            cantidad_columnas,
            estadisticas,
            encabezados,
            registros,
            error_preprocesamiento,
            preprocesamiento_completo,
            error_entrenamiento,
            resultado_entrenamiento,
            error_prediccion,
            resultado_prediccion,
            campos_prediccion or [],
            modelo_entrenado,
        )
