"""Ejercicio 1: los resultados de noviembre, para dos audiencias.

tarifas_noviembre.csv tiene los 1156 viajes de noviembre del monitoreo de
la Semana 13: la tarifa que estimo la version 1 del modelo, la que se
cobro, y si el viaje tenia tarifa fija. Este script calcula el resumen por
semana y dibuja dos graficos con los mismos datos: uno para el equipo de
datos (grafico_tecnico.png) y otro para la gerencia (grafico_ejecutivo.png).

    python graficos_tarifa.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAE_PRUEBA = 1.17

viajes = pd.read_csv("tarifas_noviembre.csv")
viajes["semana"] = pd.to_datetime(viajes["fecha_hora_inicio"]).dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
viajes["error"] = (viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]).abs()
viajes["diferencia"] = viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]

# TODO 1: el resumen por semana: "viajes" (cuantos), "mae" (promedio de
# error), "pagan_20_mas" (fraccion de viajes en que la tarifa cobrada
# supera en mas de 20% a la estimada) y "diferencia" (promedio de
# diferencia, en dolares). Redondea a 3 decimales.
viajes["paga_20_mas"] = viajes["tarifa_cobrada"] > viajes["tarifa_estimada"] * 1.20  #---------se le cobro mas de 20% sobre lo que vio en la app
resumen = viajes.groupby("semana").agg(  #---------una fila por semana
    viajes=("error", "size"),
    mae=("error", "mean"),                    #---------para el equipo de datos: el error promedio en dolares
    pagan_20_mas=("paga_20_mas", "mean"),     #---------para la gerencia: que parte de los pasajeros pago bastante mas de lo anunciado
    diferencia=("diferencia", "mean"),        #---------cuanto mas (o menos) se cobro en promedio que lo estimado
).round(3)
print(resumen.to_string())

# El grafico tecnico: el MAE por semana, separado por tipo de tarifa, con
# el MAE de prueba como referencia.
por_tipo = viajes.groupby(["semana", "es_tarifa_fija"])["error"].mean().unstack()
por_tipo.columns = ["Taximetro", "Tarifa fija"]
figura, eje = plt.subplots(figsize=(7, 4))
# TODO 2: barras agrupadas con por_tipo.plot(kind="bar", ax=eje), una linea
# horizontal en MAE_PRUEBA (eje.axhline, punteada, con label), la
# leyenda, y titulo y ejes que digan que se mide y en que unidad.
AZUL, NARANJA, TINTA, TINTA_SUAVE, GRILLA = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"  #---------colores de la paleta de referencia
por_tipo.plot(kind="bar", ax=eje, color=[AZUL, NARANJA], width=0.7, edgecolor="white", linewidth=2)  #---------dos series: taximetro y tarifa fija
eje.axhline(MAE_PRUEBA, color=TINTA_SUAVE, linestyle="--", linewidth=1.5, label=f"MAE en prueba ({MAE_PRUEBA})")  #---------la referencia
eje.set_title("MAE por semana y tipo de tarifa (version 1, noviembre)", color=TINTA, loc="left")
eje.set_xlabel("Semana (lunes)", color=TINTA_SUAVE)
eje.set_ylabel("MAE (dolares por viaje)", color=TINTA_SUAVE)
eje.tick_params(colors=TINTA_SUAVE, rotation=0)
eje.yaxis.grid(True, color=GRILLA)
eje.set_axisbelow(True)
for lado in ["top", "right"]:
    eje.spines[lado].set_visible(False)
eje.legend(frameon=False)
figura.tight_layout()
figura.savefig("grafico_tecnico.png", dpi=150)

# El grafico ejecutivo: una sola serie, con el mensaje en el titulo.
figura, eje = plt.subplots(figsize=(7, 4))
# TODO 3: una barra por semana con el porcentaje de pasajeros que pagaron mas
# de 20% sobre lo estimado (resumen["pagan_20_mas"] * 100), las dos
# ultimas semanas de otro color, el valor encima de cada barra, y un
# titulo que diga la conclusion, no la metrica.
GRIS = "#b9b8b3"
porcentajes = resumen["pagan_20_mas"] * 100
colores = [GRIS] * (len(porcentajes) - 2) + [NARANJA] * 2  #---------las dos ultimas semanas se destacan, las normales quedan en gris
barras = eje.bar(porcentajes.index, porcentajes.values, color=colores, width=0.6)
for barra, valor in zip(barras, porcentajes.values):
    eje.text(barra.get_x() + barra.get_width() / 2, valor + 1.5, f"{valor:.0f}%", ha="center", color=TINTA, fontsize=11)  #---------el valor encima de cada barra
eje.set_title("Desde el 16 de noviembre, casi la mitad de los pasajeros\npaga mas de 20% sobre la tarifa que le mostro la app", color=TINTA, loc="left")  #---------el titulo es la conclusion
#---------sin eje vertical: el titulo dice que se mide y cada barra lleva su porcentaje
eje.set_xlabel("Semana de noviembre (lunes)", color=TINTA_SUAVE)
eje.set_ylim(0, max(porcentajes.max() * 1.2, 10))
eje.tick_params(colors=TINTA_SUAVE)
for lado in ["top", "right", "left"]:
    eje.spines[lado].set_visible(False)
eje.set_yticks([])
figura.tight_layout()
figura.savefig("grafico_ejecutivo.png", dpi=150)
print("Graficos guardados: grafico_tecnico.png y grafico_ejecutivo.png")
