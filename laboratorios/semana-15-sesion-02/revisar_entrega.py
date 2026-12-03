"""Revisa que tu proyecto tenga cada pieza del PSet 4 en su lugar.

Correlo desde la raiz del repositorio:

    python laboratorios/semana-15-sesion-02/revisar_entrega.py psets/proyecto

Mira los archivos, no los ejecuta: que una pieza diga OK significa que esta
donde la busco y tiene lo minimo, no que funcione. Que funcione lo compruebas
con la prueba de la maquina limpia del laboratorio. No lo modifiques.
"""

import os
import re
import sys


def leer(ruta):
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf-8", errors="ignore") as archivo:
        return archivo.read()


def textos_en(carpeta, extensiones):
    """El texto de todos los archivos de la carpeta (y sus subcarpetas) con
    alguna de esas extensiones, unido en uno solo."""
    partes = []
    if not os.path.isdir(carpeta):
        return ""
    for raiz, carpetas, archivos in os.walk(carpeta):
        carpetas[:] = [c for c in carpetas if not c.startswith(".") and c != "__pycache__"]
        for nombre in archivos:
            if nombre.endswith(extensiones):
                partes.append(leer(os.path.join(raiz, nombre)) or "")
    return "\n".join(partes)


def revisar(proyecto):
    """Una lista de (pieza, estado, detalle), con estado OK, FALTA o REVISA."""
    en = lambda *partes: os.path.join(proyecto, *partes)
    resultados = []

    def anotar(pieza, condicion, faltante, detalle):
        """faltante es False si el archivo existe, o el texto que dice que falta."""
        if condicion:
            resultados.append((pieza, "OK", ""))
        elif faltante:
            resultados.append((pieza, "FALTA", faltante))
        else:
            resultados.append((pieza, "REVISA", detalle))

    def falta(ruta, texto):
        return f"no existe {ruta}" if texto is None else False

    despliegue = leer(en("docs", "despliegue.md"))
    anotar("Patron de despliegue", despliegue is not None and re.search(r"batch|online|lotes|en linea|en línea", despliegue, re.I),
           falta("docs/despliegue.md", despliegue), "docs/despliegue.md no dice si el patron es batch u online")

    pruebas_pipeline = leer(en("modelado", "test_pipeline_proyecto.py"))
    cantidad = len(re.findall(r"^def test_", pruebas_pipeline or "", re.M))
    anotar("Pruebas del pipeline", cantidad >= 3 and "assert" in (pruebas_pipeline or ""),
           falta("modelado/test_pipeline_proyecto.py", pruebas_pipeline), f"modelado/test_pipeline_proyecto.py tiene {cantidad} pruebas; se piden al menos 3 con assert")

    faltan = [nombre for nombre in ["api.py", "test_api.py", "Dockerfile", "requirements.txt"] if not os.path.exists(en("servicio", nombre))]
    requisitos = leer(en("servicio", "requirements.txt")) or ""
    sin_version = [linea.strip() for linea in requisitos.splitlines() if linea.strip() and not linea.startswith("#") and "==" not in linea]
    if faltan:
        anotar("Servicio de prediccion", False, "falta en servicio/: " + ", ".join(faltan), "")
    else:
        anotar("Servicio de prediccion", not sin_version, False, "versiones sin fijar en servicio/requirements.txt: " + ", ".join(sin_version))

    codigo_servicio = textos_en(en("servicio"), (".py",))
    anotar("Modelo registrado y versionado", "models:/" in codigo_servicio or "MlflowClient" in codigo_servicio,
           codigo_servicio == "" and "servicio/ no tiene archivos .py", "ningun archivo de servicio/ carga el modelo desde el registro (models:/... o MlflowClient)")

    anotar("Metricas del servicio", "/metricas" in codigo_servicio, codigo_servicio == "" and "servicio/ no tiene archivos .py",
           "servicio/ no tiene una ruta /metricas")

    analisis_deriva = textos_en(en("monitoreo"), (".py", ".ipynb"))
    anotar("Simulacion de deriva", re.search(r"psi", analisis_deriva, re.I) is not None, analisis_deriva == "" and "monitoreo/ no tiene notebooks ni scripts",
           "monitoreo/ no tiene un notebook o script que calcule el PSI")
    anotar("Alerta de deriva en el servicio", "deriva" in codigo_servicio.lower(), codigo_servicio == "" and "servicio/ no tiene archivos .py",
           "servicio/ no menciona la deriva")

    pdfs = [nombre for nombre in ["resultados_tecnico.pdf", "resultados_ejecutivo.pdf"] if not os.path.exists(en("docs", nombre))]
    anotar("Resultados, tecnico y ejecutivo", not pdfs, "falta en docs/: " + ", ".join(pdfs), "")

    criterio = leer(en("docs", "criterio_retirada.md"))
    anotar("Criterio de retirada", criterio is not None and re.search(r"retir", criterio, re.I) and re.search(r"ajust", criterio, re.I),
           falta("docs/criterio_retirada.md", criterio), "docs/criterio_retirada.md no distingue ajustar de retirar")

    readme = leer(en("README.md"))
    seccion = re.search(r"^#+\s*C[oó]mo correr el servicio\s*\n+(.*)", readme or "", re.M | re.I)
    if seccion is None:
        anotar("README: Como correr el servicio", False, falta("README.md", readme), "README.md no tiene la seccion 'Como correr el servicio'")
    else:
        anotar("README: Como correr el servicio", not seccion.group(1).startswith("["), False,
               "la seccion 'Como correr el servicio' todavia tiene el texto entre corchetes de la plantilla")

    decision = leer(en("docs", "decision_modelo.md"))
    anotar("run_id del modelo elegido", decision is not None and re.search(r"\b[0-9a-f]{32}\b", decision),
           falta("docs/decision_modelo.md", decision), "docs/decision_modelo.md no tiene un run_id de MLflow (32 caracteres hexadecimales)")

    raiz_repositorio = os.path.dirname(os.path.dirname(os.path.abspath(proyecto)))
    flujo = textos_en(os.path.join(raiz_repositorio, ".github", "workflows"), (".yml", ".yaml"))
    anotar("GitHub Actions", "pytest" in flujo, flujo == "" and "no hay un workflow en .github/workflows", "el workflow de .github/workflows no corre pytest")

    return resultados


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("Uso: python laboratorios/semana-15-sesion-02/revisar_entrega.py psets/proyecto")
    resultados = revisar(sys.argv[1])
    for pieza, estado, detalle in resultados:
        print(f"{estado:7}{pieza}" + (f": {detalle}" if detalle else ""))
    listas = sum(1 for _, estado, _ in resultados if estado == "OK")
    print(f"\n{listas} de {len(resultados)} piezas en su lugar.")
