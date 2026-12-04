# La imagen del servicio de demanda semanal. Se construye desde psets/proyecto/, porque necesita
# modelado/ ademas de servicio/. Antes, exporta la version champion y la referencia de deriva:
#
#     python -m servicio.exportar_modelo
#     python -m monitoreo.deriva_proyecto
#     docker build -f servicio/Dockerfile -t servicio-demanda .
#     docker run -p 8000:8000 -v "$(pwd)/data/processed:/app/data/processed:ro" servicio-demanda
#
# La historia diaria (data/processed/obt_muestra.parquet) llega con el volumen, no dentro de la imagen.
FROM python:3.11-slim
WORKDIR /app

# LightGBM necesita la libreria de OpenMP del sistema, que la imagen slim no trae.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Dependencias antes que codigo: si solo cambia el codigo, esta capa se reutiliza.
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt

# El mismo codigo de features y preparacion con que se entreno el modelo.
COPY modelado/config_proyecto.py modelado/features_proyecto.py modelado/pipeline_proyecto.py modelado/
# El modelo, su numero de version y sus cuantiles: la imagen no depende del servidor de MLflow.
COPY servicio/api.py servicio/deriva.py servicio/modelo.joblib servicio/modelo_version.txt servicio/cuantiles.json servicio/
# La referencia del monitor de deriva, con sus umbrales (la guarda python -m monitoreo.deriva_proyecto).
COPY servicio/referencia_deriva.json servicio/
EXPOSE 8000

# 0.0.0.0: escucha en todas las interfaces del contenedor, no solo en su propio localhost.
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
