"""Treino, escolha do modelo, ajuste do threshold e serialização.

Como rodar (de dentro da pasta model/):
    python -m bankml.train
    python -m bankml.train --config config.yaml

Saída: artifacts/model.joblib (pipeline completo) e artifacts/metadata.json
(métricas, threshold, importâncias e o "dicionário" de valores aceitos, que a
web app usa pra montar o formulário).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from bankml.data import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS, clean, load_raw, split_xy
from bankml.features import build_preprocessor

MODEL_DIR = Path(__file__).resolve().parents[1]  # pasta model/
MODEL_VERSION = "1.0.0"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_candidates(cfg: dict) -> dict[str, Pipeline]:
    """Monta os dois pipelines que vão competir."""
    lr = LogisticRegression(
        **cfg["models"]["logistic_regression"],
        class_weight="balanced",  # compenso o desbalanceamento (~11% de "sim")
    )
    hgb = HistGradientBoostingClassifier(
        **cfg["models"]["hist_gradient_boosting"],
        random_state=cfg["split"]["random_state"],
    )
    return {
        "logistic_regression": Pipeline([("prep", build_preprocessor()), ("clf", lr)]),
        "hist_gradient_boosting": Pipeline([("prep", build_preprocessor()), ("clf", hgb)]),
    }


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Acha o corte de probabilidade que dá o melhor F1.

    Com classe rara, 0.5 quase nunca é o melhor corte. O modelo fica "tímido"
    e quase não diz "sim". Por isso eu escolho o corte na validação.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # precision/recall têm um elemento a mais que thresholds, por isso o [:-1]
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def classification_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def lift_table(y_true, proba, steps=(0.1, 0.2, 0.3, 0.5)) -> list[dict]:
    """A métrica que eu mais gosto de mostrar pro negócio:
    "se eu ligar só para os X% com maior score, alcanço Y% de quem aceitaria".
    """
    order = np.argsort(-proba)
    y_sorted = np.asarray(y_true)[order]
    total_pos = y_sorted.sum()
    rows = []
    for frac in steps:
        k = int(round(len(y_sorted) * frac))
        captured = y_sorted[:k].sum()
        rows.append(
            {
                "contact_top_pct": int(round(frac * 100)),
                "positives_captured_pct": round(float(captured / total_pos * 100), 1),
                "conversion_rate_pct": round(float(captured / max(k, 1) * 100), 1),
            }
        )
    return rows


def feature_schema(X: pd.DataFrame) -> dict:
    """Guardo os valores possíveis de cada coluna. A web app usa isso pra montar
    os selects e os sliders, aí eu não preciso repetir listas em três lugares."""
    categorical = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL_COLUMNS}
    numeric = {
        c: {
            "min": float(X[c].min()),
            "max": float(X[c].max()),
            "median": float(X[c].median()),
        }
        for c in NUMERIC_COLUMNS
    }
    return {"categorical": categorical, "numeric": numeric, "order": FEATURE_COLUMNS}


# ----------------------------------------------------------------------------
# Treino
# ----------------------------------------------------------------------------
def train(config_path: str | Path = MODEL_DIR / "config.yaml", output_dir: str | Path | None = None,
          data_path: str | Path | None = None, sample: int | None = None) -> dict:
    """Roda o fluxo inteiro e devolve os metadados.

    `sample` e `data_path` existem pros testes: dá pra treinar com uma amostra
    pequena em segundos sem mexer no config.
    """
    cfg = load_config(config_path)
    split_cfg = cfg["split"]
    seed = split_cfg["random_state"]

    raw_path = Path(data_path) if data_path else MODEL_DIR / cfg["data"]["path"]
    df = clean(load_raw(raw_path, sep=cfg["data"]["separator"]), cfg["data"]["drop_columns"])
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=seed).reset_index(drop=True)
    X, y = split_xy(df)
    print(f"Base: {len(df):,} linhas | taxa de 'sim': {y.mean():.1%}")

    # Split estratificado: treino / validação / teste.
    # O teste fica guardado e só é usado uma vez, no final.
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=split_cfg["test_size"], stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=split_cfg["validation_size"], stratify=y_tmp, random_state=seed
    )
    print(f"Treino: {len(X_train):,} | Validação: {len(X_val):,} | Teste: {len(X_test):,}")

    # 1) Treino os candidatos e comparo na validação
    comparison = {}
    fitted = {}
    for name, pipe in build_candidates(cfg).items():
        pipe.fit(X_train, y_train)
        proba_val = pipe.predict_proba(X_val)[:, 1]
        comparison[name] = {
            "val_pr_auc": round(float(average_precision_score(y_val, proba_val)), 4),
            "val_roc_auc": round(float(roc_auc_score(y_val, proba_val)), 4),
        }
        fitted[name] = (pipe, proba_val)
        print(f"  {name:<24} PR-AUC={comparison[name]['val_pr_auc']:.4f}  ROC-AUC={comparison[name]['val_roc_auc']:.4f}")

    best_name = max(comparison, key=lambda n: comparison[n]["val_pr_auc"])
    best_pipe, best_val_proba = fitted[best_name]
    print(f"Vencedor: {best_name}")

    # 2) Ajusto o threshold na validação (nunca no teste!)
    threshold = best_f1_threshold(y_val.to_numpy(), best_val_proba)
    print(f"Threshold escolhido (melhor F1 na validação): {threshold:.3f}")

    # 3) Avaliação final no teste
    proba_test = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = classification_metrics(y_test, proba_test, threshold)
    test_metrics_default = classification_metrics(y_test, proba_test, 0.5)
    print(f"Teste -> PR-AUC={test_metrics['pr_auc']}  ROC-AUC={test_metrics['roc_auc']}  "
          f"F1={test_metrics['f1']}  Precision={test_metrics['precision']}  Recall={test_metrics['recall']}")

    # 4) Importância por permutação, nas colunas ORIGINAIS (não nas dummies),
    #    pra ficar fácil de explicar: "embaralhando euribor3m, o modelo piora X".
    n_imp = min(3000, len(X_test))
    imp = permutation_importance(
        best_pipe,
        X_test.iloc[:n_imp],
        y_test.iloc[:n_imp],
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )
    importance = sorted(
        (
            {"feature": col, "importance": round(float(m), 5), "std": round(float(s), 5)}
            for col, m, s in zip(X_test.columns, imp.importances_mean, imp.importances_std)
        ),
        key=lambda r: r["importance"],
        reverse=True,
    )

    metadata = {
        "model_name": best_name,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "dataset": {
            "name": "Bank Marketing (UCI, bank-additional-full)",
            "rows": int(len(df)),
            "positive_rate": round(float(y.mean()), 4),
            "dropped_columns": cfg["data"]["drop_columns"],
        },
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "candidates": comparison,
        "threshold": round(threshold, 4),
        "metrics_test": test_metrics,
        "metrics_test_threshold_0_5": test_metrics_default,
        # de 5 em 5%, pra web app conseguir desenhar a curva de ganho inteira
        "lift": lift_table(y_test.to_numpy(), proba_test, steps=tuple(i / 20 for i in range(1, 21))),
        "feature_importance": importance,
        "feature_schema": feature_schema(X),
    }

    out_dir = Path(output_dir) if output_dir else MODEL_DIR / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out_dir / cfg["output"]["model_file"])
    with open(out_dir / cfg["output"]["metadata_file"], "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Artefatos salvos em: {out_dir}")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina o modelo de propensão do Bank Marketing.")
    parser.add_argument("--config", default=str(MODEL_DIR / "config.yaml"))
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    train(args.config, args.output_dir)


if __name__ == "__main__":
    main()
