"""Convierte las rutas absolutas de artefactos de mlflow.db en rutas relativas.

MLflow guarda en mlflow.db la ruta completa de cada artefacto (por ejemplo
/home/usuario/Desktop/analisis-datos/mlruns/1/...). Al clonar el repositorio en otra
computadora esas rutas no existen, y la interfaz de MLflow no puede mostrar figuras
ni cargar modelos. Este script reemplaza ese prefijo por la ruta relativa "mlruns",
para que todo funcione al ejecutar MLflow desde la carpeta que contiene mlflow.db.

Uso, desde la carpeta que contiene mlflow.db y mlruns/:
    python hacer_mlflow_portable.py

Antes de modificar la base, guarda una copia en mlflow.db.bak.
"""
import shutil
import sqlite3
from pathlib import Path

DB = Path("mlflow.db")
NUEVO_PREFIJO = "mlruns"

# Columnas que guardan rutas de artefactos
COLUMNAS = [
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "storage_location"),
]


def detectar_prefijo(con):
    # Toma la ruta de artefactos del primer experimento con ruta absoluta y devuelve lo que hay antes de /mlruns
    for (ubicacion,) in con.execute("SELECT artifact_location FROM experiments"):
        if ubicacion and ubicacion.startswith("/") and "/mlruns" in ubicacion:
            return ubicacion.split("/mlruns")[0] + "/mlruns"
    return None


def main():
    if not DB.exists():
        raise SystemExit("No se encontró mlflow.db en la carpeta actual.")
    if not Path(NUEVO_PREFIJO).is_dir():
        raise SystemExit("No se encontró la carpeta mlruns/ junto a mlflow.db.")

    con = sqlite3.connect(DB)
    viejo = detectar_prefijo(con)
    if viejo is None:
        print("Las rutas ya son relativas: no hay nada que cambiar.")
        return

    shutil.copy(DB, DB.with_suffix(".db.bak"))
    print(f"Copia de seguridad: {DB.with_suffix('.db.bak')}")
    print(f"Reemplazando '{viejo}' por '{NUEVO_PREFIJO}'")

    tablas = {t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for tabla, columna in COLUMNAS:
        if tabla not in tablas:
            continue
        cur = con.execute(
            f"UPDATE {tabla} SET {columna} = REPLACE({columna}, ?, ?) WHERE {columna} LIKE ?",
            (viejo, NUEVO_PREFIJO, viejo + "%"),
        )
        print(f"  {tabla}.{columna}: {cur.rowcount} filas actualizadas")
    con.commit()
    con.close()
    print("Listo. Ejecutá 'mlflow ui --backend-store-uri sqlite:///mlflow.db' desde esta carpeta para verificar.")


if __name__ == "__main__":
    main()
