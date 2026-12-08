# Proyecto-Final-de-Fundamentos-de-IA
Aplicación web interactiva para analizar archivos CSV, visualizar estadísticas descriptivas y entrenar, evaluar y probar modelos predictivos (regresión) y logísticos (clasificación) en tiempo real. Proyecto final de Fundamentos de Inteligencia Artificial.

## Arquitectura

La aplicación sigue el patrón Modelo-Vista-Controlador (MVC). La vista se encuentra en `webapp/views/`, y los controladores se organizan por responsabilidad en `webapp/controllers/`:

- `index.py`: recibe las solicitudes HTTP y coordina los controladores.
- `cargar_csv.py`: valida y carga archivos CSV.
- `explorar_datos.py`: calcula estadísticas descriptivas.
- `preprocesar.py`: transforma variables y guarda el dataset preprocesado.
- `entrenar.py`: entrena, evalúa y guarda modelos.
- `predecir.py`: realiza predicciones con un modelo entrenado.
- `rutas.py`: centraliza las rutas de archivos persistidos.
