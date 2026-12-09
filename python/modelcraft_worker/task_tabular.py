"""Tables: predict one column from the others with scikit-learn.

Models (``model_id``):
* ``hist_gb``       — histogram gradient boosting, native categorical support (the default);
* ``random_forest`` — a forest of decision trees;
* ``linear``        — logistic / ridge regression (fast, easy to interpret).

The saved ``model.joblib`` is a complete scikit-learn Pipeline (preprocessing +
model) that takes a DataFrame with the original column names. ``coerce_frame``
turns raw text values (CSV, Excel, the UI form) into the types the model expects
and is shared by training, ``serve`` and ``export``.
"""

import contextlib
import math
import os

import numpy as np
import pandas as pd

from .common import label_str, read_table, save_meta, set_seed, split_indices
from .events import FriendlyError, Progress, StopRequested, done, log, metric, stage, t

MODEL_FILE = "model.joblib"
MISSING = ""               # empty category cells are a category of their own (also what ONNX inputs carry)
MAX_CATEGORIES = 200       # more distinct values than this → free text or IDs, not a category
CHUNKS = 15                # trees are added in this many steps: progress, metrics and stop points
NUMERIC_SHARE = 0.95       # a text column is numeric if this share of its values parses as numbers
MAX_IMPORTANCE_ROWS = 2000
MAX_CHOICES = 100
SMALL_TABLE = 20000         # below this many rows one CPU thread is faster than many


# --------------------------------------------------------------------------- value parsing

def to_number(col: pd.Series) -> pd.Series:
    """Numbers written as text → float: "1 234,5" → 1234.5. Unparseable or empty → NaN."""
    if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
        return col.astype(float)
    text = col.astype("string").str.replace(r"[\s  ']", "", regex=True).str.replace(",", ".", regex=False)
    parsed = pd.to_numeric(text, errors="coerce")
    return pd.Series(np.asarray(parsed.to_numpy(dtype=float, na_value=np.nan)), index=col.index, dtype=float)


def as_text(col: pd.Series) -> pd.Series:
    """Category values as stripped strings (object dtype); empty or missing → NaN."""

    def convert(value):
        if pd.isna(value):
            return np.nan
        return label_str(value) or np.nan

    return col.astype(object).map(convert).astype(object)


def coerce_frame(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Brings raw values to the types the model was trained on (see ``features`` in modelcraft.json):
    numbers → float (empty → NaN), categories → text (empty → "")."""
    out = {}
    for f in features:
        col = df[f["name"]] if f["name"] in df.columns else pd.Series(np.nan, index=df.index)
        out[f["name"]] = to_number(col) if f["kind"] == "num" else as_text(col).fillna(MISSING).astype(object)
    return pd.DataFrame(out, index=df.index)


def _is_numeric(col: pd.Series) -> bool:
    filled = int(col.notna().sum())
    return filled > 0 and int(to_number(col).notna().sum()) >= NUMERIC_SHARE * filled


def _nice(value: float):
    value = float(value)
    return int(value) if value.is_integer() else round(value, 4)


# --------------------------------------------------------------------------- columns

def _choose_features(df: pd.DataFrame, target: str, ignored: set) -> list:
    """Decides which columns the model uses and how (number or category); explains skipped ones."""
    features = []
    for name in df.columns:
        if name == target or name in ignored:
            continue
        col = df[name]
        filled = int(col.notna().sum())
        if filled == 0:
            log(t(f"Колонка «{name}» пустая — пропускаем.", f"Column “{name}” is empty — skipped."))
            continue
        if _is_numeric(col):
            kind, unique = "num", to_number(col).nunique()
        else:
            kind, unique = "cat", as_text(col).nunique()
        if unique <= 1:
            log(t(f"В колонке «{name}» всегда одно и то же значение — пропускаем.",
                  f"Column “{name}” always has the same value — skipped."))
            continue
        if kind == "cat" and (unique > MAX_CATEGORIES or (unique > 20 and unique > 0.5 * filled)):
            log(t(f"Колонка «{name}» похожа на свободный текст или номера ({unique} разных значений) — "
                  "модель её не использует.",
                  f"Column “{name}” looks like free text or IDs ({unique} distinct values) — not used by the model."))
            continue
        features.append({"name": name, "kind": kind})
    if not features:
        raise FriendlyError(
            t("Не осталось колонок, по которым можно учиться.", "No usable columns left to learn from."),
            code="data",
            hint=t("Проверьте, что в таблице кроме целевой есть другие заполненные колонки.",
                   "Make sure the table has other filled columns besides the target."),
        )
    return features


def _thread_limit(small: bool):
    """Limits BLAS/OpenMP to one thread for small tables (see ``SMALL_TABLE``)."""
    if not small:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits  # a scikit-learn dependency
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(1)


def _describe_features(features: list, X: pd.DataFrame) -> None:
    """Adds what the UI needs to build an input form: defaults, ranges, choices."""
    for f in features:
        col = X[f["name"]].dropna()
        col = col[col != MISSING]
        if f["kind"] == "num":
            f.update(default=_nice(col.median()), min=_nice(col.min()), max=_nice(col.max()))
        else:
            counts = col.value_counts()
            f.update(default=str(counts.index[0]), choices=[str(v) for v in counts.index[:MAX_CHOICES]])


# --------------------------------------------------------------------------- model

def _build(model_id: str, classification: bool, features: list, train_cfg: dict, seed: int):
    """Returns (preprocessor, estimator, name of the size parameter that grows during training)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    num = [f["name"] for f in features if f["kind"] == "num"]
    cat = [f["name"] for f in features if f["kind"] == "cat"]
    depth = int(train_cfg.get("max_depth") or 0) or None
    one_hot = OneHotEncoder(handle_unknown="ignore")

    if model_id == "hist_gb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        lr = float(train_cfg.get("learning_rate") or 0.1)
        lr = lr if 0 < lr <= 1 else 0.1
        # Categories become integer codes (unknown → NaN) and the trees split on them natively.
        codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
        pre = ColumnTransformer([("num", "passthrough", num), ("cat", codes, cat)])
        cls = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        model = cls(learning_rate=lr, max_depth=depth, max_iter=1, warm_start=True, early_stopping=False,
                    categorical_features=[False] * len(num) + [True] * len(cat), random_state=seed)
        return pre, model, "max_iter"
    if model_id == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num), ("cat", one_hot, cat)])
        cls = RandomForestClassifier if classification else RandomForestRegressor
        model = cls(n_estimators=1, max_depth=depth, warm_start=True, n_jobs=-1, random_state=seed)
        return pre, model, "n_estimators"
    if model_id == "linear":
        from sklearn.linear_model import LogisticRegression, Ridge

        scaled = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        pre = ColumnTransformer([("num", scaled, num), ("cat", one_hot, cat)])
        model = LogisticRegression(max_iter=2000) if classification else Ridge()
        return pre, model, None
    raise FriendlyError(t(f"Неизвестная модель для таблиц: {model_id}", f"Unknown table model: {model_id}"), code="data")


def _scores(classification: bool, y_true, y_pred) -> dict:
    from sklearn import metrics as m

    if classification:
        return {"accuracy": m.accuracy_score(y_true, y_pred), "f1": m.f1_score(y_true, y_pred, average="macro")}
    mse = m.mean_squared_error(y_true, y_pred)
    r2 = m.r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    return {"mae": m.mean_absolute_error(y_true, y_pred), "rmse": math.sqrt(mse), "r2": r2}


def _importances(pipe, X_val, y_val, seed: int) -> list:
    """Permutation importance: how much the score drops when a column's values are shuffled."""
    from sklearn.inspection import permutation_importance

    if len(X_val) > MAX_IMPORTANCE_ROWS:
        X_val = X_val.sample(MAX_IMPORTANCE_ROWS, random_state=seed)
        y_val = y_val.loc[X_val.index]
    result = permutation_importance(pipe, X_val, y_val, n_repeats=3, random_state=seed, n_jobs=1)
    items = [{"name": name, "value": max(0.0, float(v))} for name, v in zip(X_val.columns, result.importances_mean)]
    return sorted(items, key=lambda item: -item["value"])[:20]


# --------------------------------------------------------------------------- training

def train(cfg: dict, stopper) -> None:
    import joblib
    from sklearn.pipeline import Pipeline

    data, train_cfg = cfg["data"], cfg.get("train", {})
    seed = int(train_cfg.get("seed", 42))
    model_id = cfg.get("model_id") or "hist_gb"
    out_dir = cfg["output_dir"]
    set_seed(seed)

    stage("prepare", t("Читаем таблицу…", "Reading the table…"))
    df = read_table(data)
    target = data.get("target_col") or ""
    if target not in df.columns:
        raise FriendlyError(
            t(f"В таблице нет колонки «{target}».", f"The table has no column “{target}”."),
            code="data",
            hint=t("Выберите на шаге «Данные», какую колонку предсказывать.",
                   "Choose the column to predict on the “Data” step."),
        )
    log(t(f"Прочитано строк: {len(df)}, колонок: {len(df.columns)}.", f"Read {len(df)} rows, {len(df.columns)} columns."))

    # ---- what are we predicting?
    y_raw = df[target]
    problem = (data.get("problem") or "Auto").lower()
    numeric_target = _is_numeric(y_raw)
    if problem == "auto":
        problem = "regression" if numeric_target and to_number(y_raw).nunique() > 20 else "classification"
    if problem == "regression" and not numeric_target:
        raise FriendlyError(
            t(f"В колонке «{target}» не числа — предсказать число не получится.",
              f"Column “{target}” does not contain numbers, so it can't be predicted as a number."),
            code="data",
            hint=t("Выберите тип задачи «Классификация».", "Choose the “Classification” problem type."),
        )
    classification = problem == "classification"
    y = as_text(y_raw) if classification else to_number(y_raw)
    keep = y.notna()
    if (~keep).sum():
        log(t(f"Строк без значения в «{target}»: {int((~keep).sum())} — пропускаем их.",
              f"Rows with an empty “{target}”: {int((~keep).sum())} — skipped."))
    df, y = df[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    if len(df) < 10:
        raise FriendlyError(t("Слишком мало строк: нужно хотя бы 10.", "Too few rows: at least 10 are needed."), code="data")
    if classification:
        n_classes = y.nunique()
        if n_classes < 2:
            raise FriendlyError(
                t(f"В колонке «{target}» всего одно значение — учиться не на чем.",
                  f"Column “{target}” has only one value — nothing to learn."),
                code="data",
            )
        log(t(f"Задача: классификация — выбрать один из {n_classes} вариантов.",
              f"Problem: classification — pick one of {n_classes} classes."))
    else:
        log(t("Задача: регрессия — предсказать число.", "Problem: regression — predict a number."))

    # ---- features
    features = _choose_features(df, target, set(data.get("ignored_cols") or []))
    X = coerce_frame(df, features)
    train_idx, val_idx = split_indices(len(X), data.get("val_split", 0.15), seed,
                                       labels=list(y) if classification else None)
    X_train, X_val, y_train, y_val = X.iloc[train_idx], X.iloc[val_idx], y.iloc[train_idx], y.iloc[val_idx]
    if classification:
        y_train, y_val = y_train.astype(str), y_val.astype(str)
    _describe_features(features, X_train)
    log(t(f"Признаков: {len(features)}. Учимся на {len(X_train)} строках, проверяем на {len(X_val)}.",
          f"Features: {len(features)}. Training on {len(X_train)} rows, checking on {len(X_val)}."))

    # ---- training: trees are added chunk by chunk (warm start) so we can report progress and stop
    stage("train", t("Обучаем модель…", "Training the model…"))
    pre, model, size_param = _build(model_id, classification, features, train_cfg, seed)
    # On small tables the trees are tiny and thread start-up/synchronisation dominates:
    # with other programs busy, multi-threaded OpenMP can be 10–50× slower than one thread.
    small = len(X_train) < SMALL_TABLE and "OMP_NUM_THREADS" not in os.environ
    if small and "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    Xt_train, Xt_val = pre.fit_transform(X_train), pre.transform(X_val)
    total = max(1, int(train_cfg.get("n_estimators") or 300)) if size_param else 1
    chunk = max(1, math.ceil(total / CHUNKS))
    sizes = list(range(chunk, total, chunk)) + [total]
    progress = Progress(total)
    stopped, scores, y_pred = False, {}, None
    with _thread_limit(small):
        for i, size in enumerate(sizes):
            if stopper.should_stop():
                if i == 0:
                    raise StopRequested()
                stopped = True
                log(t("Остановлено — сохраняем то, что успели обучить.", "Stopped — saving what has been trained so far."))
                break
            if size_param:
                model.set_params(**{size_param: size})
            model.fit(Xt_train, y_train)
            y_pred = model.predict(Xt_val)
            scores = _scores(classification, y_val, y_pred)
            for name, value in scores.items():
                if name in ("accuracy", "f1", "r2", "mae"):
                    metric(f"val_{name}", value, step=size)
            progress.update(size, force=True)

    # ---- final metrics, compared with a naive guess
    stage("evaluate", t("Проверяем модель…", "Checking the model…"))
    metrics = dict(scores, train_examples=len(X_train), val_examples=len(X_val))
    if classification:
        most_common = y_train.value_counts().index[0]
        metrics["baseline_accuracy"] = float((y_val == most_common).mean())
        log(t(f"Точность: {scores['accuracy']:.1%} (если всегда угадывать самый частый ответ — "
              f"{metrics['baseline_accuracy']:.1%}).",
              f"Accuracy: {scores['accuracy']:.1%} (always guessing the most common answer — "
              f"{metrics['baseline_accuracy']:.1%})."))
    else:
        metrics["baseline_mae"] = float((y_val - y_train.mean()).abs().mean())
        log(t(f"Средняя ошибка: {scores['mae']:.4g} (если всегда называть среднее — {metrics['baseline_mae']:.4g}).",
              f"Mean error: {scores['mae']:.4g} (always guessing the average — {metrics['baseline_mae']:.4g})."))

    pipe = Pipeline([("pre", pre), ("model", model)])
    importances = []
    if not stopped:
        try:
            importances = _importances(pipe, X_val, y_val, seed)
        except Exception as exc:  # importance is a nice-to-have, never fail the run because of it
            log(t(f"Не удалось оценить важность колонок: {exc}", f"Could not compute column importance: {exc}"), "warn")

    stage("save", t("Сохраняем модель…", "Saving the model…"))
    joblib.dump(pipe, os.path.join(out_dir, MODEL_FILE), compress=3)
    meta = {
        "task": "tabular",
        "model_id": model_id,
        "problem": problem,
        "target": target,
        "classes": [str(c) for c in model.classes_] if classification else [],
        "features": features,
        "importances": importances,
        "model_file": MODEL_FILE,
        "metrics": metrics,
    }
    if classification:
        from sklearn.metrics import confusion_matrix

        meta["confusion"] = confusion_matrix(y_val, y_pred, labels=model.classes_).tolist()
    save_meta(out_dir, meta)
    done(out_dir, metrics, stopped=stopped)
