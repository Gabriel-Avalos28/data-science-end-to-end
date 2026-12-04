"""La muestra del proyecto: 3,000 series de clase A de la OBT, con todos sus dias.

Es la misma muestra del PSet 3 del grupo (M5_forecast_pipeline, pset_3/src/datos.py). Alli se armaba
consultando M5.OBT.OBT_SALES en Snowflake; aqui se arma con la misma OBT exportada a
data/processed/obt_sales.csv.gz, con las mismas funciones de seleccion. Que sea la misma muestra se
comprueba con la huella SHA-256 del contenido: tiene que dar HUELLA_DECISION (5870b6acd9c0...).

Se corre desde psets/proyecto/ (DuckDB lee las 59 millones de filas dos veces; tarda unos 15 minutos):

    python -m modelado.muestra_proyecto

Deja data/processed/obt_muestra.parquet (5,823,000 filas: 3,000 series x 1,941 dias) y
data/processed/obt_muestra.meta.json (procedencia y huella).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.core.util.hashing import combine_hash_arrays

from modelado import config_proyecto as config

# Las 40 columnas de la OBT, en el orden de spark/build_obt.py del PSet 2.
COLUMNAS = [
    "date_key", "date", "d", "d_num",
    "item_id", "dept_id", "cat_id",
    "store_id", "state_id",
    "units", "sell_price", "revenue",
    "wm_yr_wk", "wm_fiscal_year", "wm_week_of_year", "week_seq",
    "weekday", "wday", "is_weekend", "day_of_month", "month", "quarter", "year",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2", "is_event_day", "n_events",
    "is_christmas_closed", "date_ly_364", "date_key_ly_364",
    "is_snap",
    "is_pre_launch", "is_store_closed", "is_sales_spike",
    "is_suspected_stockout_conservative", "is_suspected_stockout_nb",
    "week_idx", "_loaded_at",
]
FECHAS = ["date", "date_ly_364", "_loaded_at"]
ENTEROS = ["date_key", "d_num", "units", "wm_yr_wk", "wm_fiscal_year", "wm_week_of_year", "week_seq",
           "wday", "day_of_month", "month", "quarter", "year", "n_events", "week_idx"]
ENTEROS_NULOS = ["date_key_ly_364"]   # nulo el primer ano (fuera del calendario)
DECIMALES = ["sell_price", "revenue"]  # nulos antes del lanzamiento del producto
BOOLEANOS = ["is_weekend", "is_event_day", "is_christmas_closed", "is_snap", "is_pre_launch", "is_store_closed",
             "is_sales_spike", "is_suspected_stockout_conservative", "is_suspected_stockout_nb"]
TEXTOS = ["d", "item_id", "dept_id", "cat_id", "store_id", "state_id", "weekday",
          "event_name_1", "event_type_1", "event_name_2", "event_type_2"]
PARTE = 500_000  # filas por lectura del CSV filtrado


# ---------------------------------------------------------------------------------------------
# Lectura de la OBT exportada (reemplaza las consultas a Snowflake del PSet 3)
# ---------------------------------------------------------------------------------------------
def _duckdb():
    """Una conexion de DuckDB con poca memoria: lee el CSV de 59 millones de filas en streaming y, si ordenar
    no cabe, usa disco. Se importa aqui: el servicio no la necesita."""
    import duckdb
    con = duckdb.connect()
    con.execute("SET memory_limit = '1GB'; SET threads = 2; SET preserve_insertion_order = false;")
    con.execute(f"SET temp_directory = '{tempfile.gettempdir()}/duckdb_muestra'")
    return con


def ingresos_por_serie(ruta=config.RUTA_OBT) -> pd.DataFrame:
    """Ingreso de cada serie (item_id, store_id) en la ventana ABC: el SUM(revenue) ... GROUP BY del PSet 3."""
    with _duckdb() as con:
        ingresos = con.execute(f"""
            SELECT ITEM_ID AS item_id, STORE_ID AS store_id, CAT_ID AS cat_id,
                   SUM(CAST(NULLIF(REVENUE, '') AS DOUBLE)) AS ingreso
            FROM read_csv('{ruta}', header = true, all_varchar = true)
            WHERE CAST(D_NUM AS INTEGER) BETWEEN {config.D_ABC_INI} AND {config.D_ABC_FIN}
            GROUP BY ALL""").df()
    ingresos[["item_id", "store_id", "cat_id"]] = ingresos[["item_id", "store_id", "cat_id"]].astype("string")
    ingresos["ingreso"] = pd.to_numeric(ingresos["ingreso"]).astype("float64").fillna(0.0)  #---------sin ventas con precio: 0
    return ingresos


def escribir_series(series: pd.DataFrame, ruta_obt, ruta) -> None:
    """Todas las columnas y todos los dias de las series elegidas, con los tipos normalizados, en `ruta`
    (parquet), sin orden. ordenar_parquet las deja en orden.

    DuckDB filtra las series sin cambiar el texto del CSV (todo como texto) y deja un CSV temporal de
    5.8 millones de filas. Pandas lo lee por partes de PARTE filas, normaliza los tipos de cada parte y la
    agrega al parquet: la tabla entera nunca esta en memoria como DataFrame (no cabe en la de un Codespace).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as carpeta:
        elegidas, filtrado = Path(carpeta) / "series.csv", Path(carpeta) / "filtrado.csv"
        series[["item_id", "store_id"]].astype(str).to_csv(elegidas, index=False)
        with _duckdb() as con:
            con.execute(f"""
                COPY (
                    SELECT o.* FROM read_csv('{ruta_obt}', header = true, all_varchar = true) o
                    JOIN read_csv('{elegidas}', header = true, all_varchar = true) s
                      ON o.ITEM_ID = s.item_id AND o.STORE_ID = s.store_id
                ) TO '{filtrado}' (HEADER)""")
        texto = {c.upper(): "category" for c in TEXTOS}
        escritor = None
        try:
            #---------en el CSV un vacio es NULL (precio antes del lanzamiento, dia sin evento): na_values=[""] y nada mas
            for parte in pd.read_csv(filtrado, chunksize=PARTE, keep_default_na=False, na_values=[""], dtype=texto):
                tabla = pa.Table.from_pandas(normalizar_tipos(parte, ordenar_filas=False), preserve_index=False)
                tabla = tabla.cast(_esquema_texto_plano(tabla.schema))
                if escritor is None:
                    escritor = pq.ParquetWriter(ruta, tabla.schema, compression="zstd")
                escritor.write_table(tabla)
        finally:
            if escritor is not None:
                escritor.close()


def _esquema_texto_plano(esquema):
    """El esquema con el texto como string (no diccionario): cada parte trae su propio diccionario."""
    import pyarrow as pa
    return pa.schema([pa.field(f.name, pa.string()) if f.name in TEXTOS else f for f in esquema]).remove_metadata()


def ordenar_parquet(origen, destino) -> None:
    """Copia `origen` a `destino` con las filas en orden (item_id, store_id, d_num).

    Lee la tabla en Arrow con el texto como diccionario (unos 1.3 GB) y escribe el resultado por partes con
    `take`: no arma una segunda tabla entera.
    """
    import pyarrow.parquet as pq

    llave = pd.DataFrame({c: leer_columna(origen, c) for c in ["item_id", "store_id", "d_num"]})
    orden = _orden(llave)
    del llave
    tabla = pq.read_table(origen, read_dictionary=TEXTOS)
    esquema = _esquema_texto_plano(tabla.schema)
    with pq.ParquetWriter(destino, esquema, compression="zstd") as escritor:
        for inicio in range(0, len(orden), PARTE):
            escritor.write_table(tabla.take(orden[inicio:inicio + PARTE]).cast(esquema))


def leer_columna(ruta, c: str) -> pd.Series:
    """Una columna de la muestra en parquet, con su tipo normalizado (el texto llega como categorico)."""
    import pyarrow.parquet as pq
    s = pq.read_table(ruta, columns=[c], read_dictionary=[c] if c in TEXTOS else None).column(0).to_pandas()
    return normalizar_columna(c, s.rename(c))


# ---------------------------------------------------------------------------------------------
# Seleccion de la muestra (funciones puras, iguales a las del PSet 3)
# ---------------------------------------------------------------------------------------------
def clase_a(ingresos: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Series de clase A: las de mayor ingreso hasta acumular `umbral` del total (incluye la que lo cruza)."""
    orden = ingresos.sort_values(["ingreso", "item_id", "store_id"], ascending=[False, True, True],
                                 kind="stable").reset_index(drop=True)
    acumulado = orden["ingreso"].cumsum().to_numpy()
    k = int(np.searchsorted(acumulado, umbral * orden["ingreso"].sum(), side="left")) + 1
    return orden.iloc[:k].copy()


def seleccionar_muestra(ingresos: pd.DataFrame, n_series: int, semilla: int, umbral: float) -> pd.DataFrame:
    """Muestra estratificada (store_id x cat_id) de la clase A, con asignacion proporcional por mayor resto."""
    if ingresos.duplicated(["item_id", "store_id"]).any():
        raise ValueError("`ingresos` tiene series repetidas (item_id, store_id).")
    a = clase_a(ingresos, umbral)
    a["estrato"] = a["store_id"].astype(str) + "|" + a["cat_id"].astype(str)
    a = a.sort_values(["item_id", "store_id"]).reset_index(drop=True)
    if n_series >= len(a):
        return a

    tamanos = a.groupby("estrato").size().sort_index()
    producto = tamanos.to_numpy() * n_series
    cuotas = producto // len(a)
    restos = producto % len(a)
    faltan = n_series - int(cuotas.sum())
    for i in sorted(range(len(tamanos)), key=lambda i: (-restos[i], i))[:faltan]:
        cuotas[i] += 1

    rng = np.random.default_rng(semilla)
    elegidas = []
    for (_, grupo), cuota in zip(a.groupby("estrato", sort=True), cuotas):
        posiciones = np.sort(rng.choice(len(grupo), size=int(cuota), replace=False))
        elegidas.append(grupo.iloc[posiciones])
    return pd.concat(elegidas).sort_values(["item_id", "store_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Tipos, huella y snapshot
# ---------------------------------------------------------------------------------------------
def normalizar_columna(c: str, s: pd.Series) -> pd.Series:
    """El tipo de la columna `c` de la OBT sin importar la fuente (Snowflake, CSV o parquet)."""
    if c in FECHAS:
        s = pd.to_datetime(s)
        if s.dt.tz is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        return s.astype("datetime64[ns]")
    if c in ENTEROS:
        s = pd.to_numeric(s)
        if s.isna().any():
            raise ValueError(f"La columna {c} tiene nulos y se esperaba un entero sin nulos.")
        return s.astype("int64")
    if c in ENTEROS_NULOS:
        return pd.to_numeric(s).astype("Int64")
    if c in DECIMALES:
        return pd.to_numeric(s).astype("float64")
    if c in BOOLEANOS:
        if s.isna().any():
            raise ValueError(f"La columna {c} tiene nulos y se esperaba un booleano sin nulos.")
        return s.astype(bool)
    if c in TEXTOS:  # categorico con categorias en orden alfabetico: ordena y agrupa igual que el texto
        if isinstance(s.dtype, pd.CategoricalDtype):
            usadas = s.cat.remove_unused_categories().cat.categories
            return s.cat.set_categories(sorted(map(str, usadas)))
        texto = s.astype("string")
        return pd.Series(pd.Categorical(texto, categories=sorted(texto.dropna().unique())), index=s.index, name=c)
    return s


def normalizar_tipos(df: pd.DataFrame, ordenar_filas: bool = True) -> pd.DataFrame:
    """Nombres en minusculas, las 40 columnas en orden y los mismos tipos sin importar la fuente (texto: categorico).

    Cambia `df` en su lugar (sin copiar 5.8 millones de filas) y lo devuelve.
    """
    df.columns = [c.lower() for c in df.columns]
    faltan = [c for c in COLUMNAS if c not in df.columns]
    sobran = [c for c in df.columns if c not in COLUMNAS]
    if faltan or sobran:
        raise ValueError(f"Columnas distintas a las de la OBT. Faltan: {faltan}. Sobran: {sobran}.")
    if list(df.columns) != COLUMNAS:
        df = df[COLUMNAS]
    for c in COLUMNAS:
        df[c] = normalizar_columna(c, df[c])
    return ordenar(df) if ordenar_filas else df


def _orden(df: pd.DataFrame) -> np.ndarray:
    """Posiciones que ordenan por (item_id, store_id, d_num); el texto categorico ordena por sus codigos."""
    def codigos(c):
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            return s.cat.codes.to_numpy()
        return pd.factorize(s, sort=True)[0]
    return np.lexsort((df["d_num"].to_numpy(), codigos("store_id"), codigos("item_id")))


def ordenar(df: pd.DataFrame) -> pd.DataFrame:
    """Filas en orden (item_id, store_id, d_num). Si ya lo estan no copia nada; si no, arma el resultado
    columna por columna, soltando cada columna vieja al tomarla, para no tener dos tablas enteras en memoria."""
    orden = _orden(df)
    if np.array_equal(orden, np.arange(len(df))):
        return df if isinstance(df.index, pd.RangeIndex) and df.index.start == 0 else df.reset_index(drop=True)
    columnas = list(df.columns)
    nuevas = {}
    for c in columnas:
        nuevas[c] = df.pop(c).array.take(orden)
    return pd.DataFrame(nuevas, columns=columnas)


def _huella_de_columnas(columnas, hashes) -> str:
    #---------lo mismo que pd.util.hash_pandas_object(df[columnas], index=False), una columna a la vez:
    #---------combina los hashes de cada columna sin armar la tabla entera
    filas = combine_hash_arrays(hashes, len(columnas))
    sha = hashlib.sha256()
    sha.update(",".join(columnas).encode())
    sha.update(filas.tobytes())
    return sha.hexdigest()


def huella(df: pd.DataFrame) -> str:
    """SHA-256 del contenido (no del archivo), sin `_loaded_at`, que cambia en cada recarga del pipeline."""
    if not np.array_equal(_orden(df), np.arange(len(df))):
        df = ordenar(df.copy())
    columnas = [c for c in df.columns if c != "_loaded_at"]
    return _huella_de_columnas(columnas, (pd.util.hash_pandas_object(df[c], index=False).to_numpy()
                                          for c in columnas))


def huella_parquet(ruta=config.RUTA_MUESTRA) -> str:
    """La misma huella que huella(df), leyendo el parquet de la muestra una columna a la vez."""
    llave = pd.DataFrame({c: leer_columna(ruta, c) for c in ["item_id", "store_id", "d_num"]})
    if not np.array_equal(_orden(llave), np.arange(len(llave))):
        raise RuntimeError(f"{Path(ruta).name} no esta en orden (item_id, store_id, d_num).")
    del llave
    columnas = [c for c in COLUMNAS if c != "_loaded_at"]
    return _huella_de_columnas(columnas, (pd.util.hash_pandas_object(leer_columna(ruta, c), index=False).to_numpy()
                                          for c in columnas))


def cargar_muestra(columnas=None, ruta=config.RUTA_MUESTRA, ruta_meta=config.RUTA_META) -> tuple[pd.DataFrame, dict]:
    """Comprueba que la huella de la muestra coincide con la de su meta y lee sus columnas (todas, o las de
    `columnas`) con los tipos normalizados, en orden (item_id, store_id, d_num). Devuelve (diario, meta)."""
    meta = json.loads(Path(ruta_meta).read_text(encoding="utf-8"))
    if huella_parquet(ruta) != meta["sha256"]:
        raise RuntimeError(f"La huella de {Path(ruta).name} no coincide con la de su meta: la muestra cambio. "
                           "Vuelve a correr python -m modelado.muestra_proyecto.")
    columnas = [c for c in COLUMNAS if columnas is None or c in columnas]
    return pd.DataFrame({c: leer_columna(ruta, c) for c in columnas}), meta


def construir_muestra(ruta_obt=config.RUTA_OBT, ruta=config.RUTA_MUESTRA, ruta_meta=config.RUTA_META) -> dict:
    """Selecciona las series, las escribe desde la OBT con los tipos normalizados y guarda la meta con la huella."""
    ingresos = ingresos_por_serie(ruta_obt)
    muestra = seleccionar_muestra(ingresos, config.N_SERIES, config.SEMILLA, config.UMBRAL_ABC)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    sin_orden = Path(ruta).with_suffix(".sin_orden.parquet")
    escribir_series(muestra, ruta_obt, sin_orden)
    ordenar_parquet(sin_orden, ruta)
    sin_orden.unlink()
    llave = pd.DataFrame({c: leer_columna(ruta, c) for c in ["item_id", "store_id"]})
    filas, n_series = len(llave), int(llave.drop_duplicates().shape[0])
    del llave
    esperadas = len(muestra) * config.D_FIN
    if filas != esperadas:
        raise RuntimeError(f"Se leyeron {filas:,} filas y se esperaban {esperadas:,} "
                           f"({len(muestra):,} series x {config.D_FIN} dias).")
    meta = {
        "tabla_origen": config.TABLA_ORIGEN,
        "fuente": "obt_sales.csv.gz (exportacion de la OBT del PSet 2)",
        "fecha_corte": leer_columna(ruta, "date").max().date().isoformat(),
        "fecha_extraccion": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filas": int(filas),
        "series": n_series,
        "sha256": huella_parquet(ruta),
        "n_series": config.N_SERIES, "semilla": config.SEMILLA, "umbral_abc": config.UMBRAL_ABC,
        "d_abc_ini": config.D_ABC_INI, "d_abc_fin": config.D_ABC_FIN,
        "series_clase_a": int(len(clase_a(ingresos, config.UMBRAL_ABC))),
        "series_total": int(len(ingresos)),
    }
    Path(ruta_meta).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    meta = construir_muestra()
    igual = meta["sha256"] == config.HUELLA_DECISION
    print(f"Muestra guardada: {meta['filas']:,} filas, {meta['series']:,} series "
          f"(de {meta['series_clase_a']:,} de clase A y {meta['series_total']:,} en total), corte {meta['fecha_corte']}")
    print(f"Huella {meta['sha256'][:12]}...: {'la MISMA' if igual else 'DISTINTA a la'} del PSet 3 ({config.HUELLA_DECISION[:12]}...)")
