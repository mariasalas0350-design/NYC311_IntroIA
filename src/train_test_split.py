# DEL REPOSITORIO DEL MAESTRO, ESTO LO VAMOS A MODIFICAR DESPUÉS.


# Validación temporal por bloques de días

import numpy as np
import pandas as pd

from src.config import TEST_DAYS, N_SPLITS, VAL_DAYS, GAP_DAYS, TARGET


def _train_positions(df, cutoff):
    """Posiciones de las filas de entrenamiento para una fecha de corte (cutoff)."""
    limite = cutoff - pd.Timedelta(days=GAP_DAYS)
    mask = (df["created_date"] < limite) & (df["closed_date"] <= cutoff)
    return np.flatnonzero(mask.to_numpy())

def _check_no_leakage(df, train_idx, eval_idx, cutoff):
    """Verifica que el entrenamiento no use información posterior a la fecha de corte."""
    train = df.iloc[train_idx]
    ev = df.iloc[eval_idx]
    assert len(train) > 0 and len(ev) > 0, "Corte vacío: revisa los parámetros de config.py"
    assert train["closed_date"].max() <= cutoff, "Fuga: hay etiquetas posteriores al corte"
    assert train["created_date"].max() < ev["created_date"].min(), "El entrenamiento debe ser anterior a la evaluación"

def make_temporal_splits(df):
    """
    df: DataFrame ordenado por created_date (con closed_date) y con índice 0..n-1.
    Devuelve:
        cv_splits   -> lista de N_SPLITS tuplas (train_idx, val_idx), con posiciones
        final_split -> tupla (train_idx, test_idx) para la prueba final
    """
    fin = df["created_date"].max().normalize() + pd.Timedelta(days=1)
    test_start = fin - pd.Timedelta(days=TEST_DAYS)

    cv_splits = []
    for k in range(N_SPLITS):
        val_start = test_start - pd.Timedelta(days=(N_SPLITS - k) * VAL_DAYS)
        val_end = val_start + pd.Timedelta(days=VAL_DAYS)

        train_idx = _train_positions(df, val_start)
        val_mask = (df["created_date"] >= val_start) & (df["created_date"] < val_end)
        val_idx = np.flatnonzero(val_mask.to_numpy())

        _check_no_leakage(df, train_idx, val_idx, val_start)
        cv_splits.append((train_idx, val_idx))

    # Prueba final: se entrena con todo lo que se conocía al inicio del bloque de prueba
    train_idx = _train_positions(df, test_start)
    test_idx = np.flatnonzero((df["created_date"] >= test_start).to_numpy())
    _check_no_leakage(df, train_idx, test_idx, test_start)
    final_split = (train_idx, test_idx)

    return cv_splits, final_split

def describe_splits(df, cv_splits, final_split):
    """Tabla con fechas y tamaño de cada corte (para el README)."""
    nombres = [f"corte_{k + 1}" for k in range(len(cv_splits))] + ["prueba_final"]
    filas = []
    for nombre, (train_idx, eval_idx) in zip(nombres, cv_splits + [final_split]):
        train, ev = df.iloc[train_idx], df.iloc[eval_idx]
        filas.append({
            "corte": nombre,
            "train_desde": train["created_date"].min().date(),
            "train_hasta": train["created_date"].max().date(),
            "eval_desde": ev["created_date"].min().date(),
            "eval_hasta": ev["created_date"].max().date(),
            "n_train": len(train),
            "n_eval": len(ev),
            "%P_24h_train": round(100 * train[TARGET].mean(), 1),
            "%P_24h_eval": round(100 * ev[TARGET].mean(), 1),
        })
    return pd.DataFrame(filas)

