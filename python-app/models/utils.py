import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import sys
sys.path.append('/app')
import pickle
import json
from datetime import datetime
import numpy as np
import pandas as pd
import random
import logging
from collections import Counter
from tensorflow.keras.models import load_model

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import precision_recall_curve, f1_score
from sklearn.base import clone

import warnings
warnings.filterwarnings("ignore")

# local DB client (use your existing)
from db_client import connect, read_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("combined_fixed_utils")

# Global constants (same as в оригинале)
RNG = 42
np.random.seed(RNG)
random.seed(RNG)

OUTPUT_DIR = "/data_py"
os.makedirs(OUTPUT_DIR, exist_ok=True)

UNDERSAMPLE_RATIO = 10
BINARY_DESIRED_PRECISION = 0.90
TOP_K_FALLBACK = 100

def log_model_version_sql(model_version: str, description: str = None, config: dict = None):
    """
    Записывает или обновляет запись в таблице ModelVersions:
      ModelVersion NVARCHAR(50) PRIMARY KEY,
      CreatedAt DATETIME NOT NULL,
      Description NVARCHAR(255),
      ConfigJson NVARCHAR(MAX)
    """
    try:
        from db_client import connect
    except Exception as e:
        raise RuntimeError(f"Cannot import db_client.connect: {e}")

    cfg_json = None
    if config is not None:
        try:
            cfg_json = json.dumps(config, ensure_ascii=False, default=str)
        except Exception:
            cfg_json = repr(config)

    now = datetime.utcnow()

    sql = """
    IF EXISTS (SELECT 1 FROM dbo.ModelVersions WHERE ModelVersion = ?)
    BEGIN
        UPDATE dbo.ModelVersions
        SET CreatedAt = ?, Description = ?, ConfigJson = ?
        WHERE ModelVersion = ?;
    END
    ELSE
    BEGIN
        INSERT INTO dbo.ModelVersions (ModelVersion, CreatedAt, Description, ConfigJson)
        VALUES (?, ?, ?, ?);
    END
    """

    # ВАЖНО: порядок параметров должен соответствовать количеству и порядку "?" в SQL.
    # Плейсхолдеры: 1=ModelVersion (IF EXISTS),
    #                2=CreatedAt (UPDATE),
    #                3=Description (UPDATE),
    #                4=ConfigJson (UPDATE),
    #                5=ModelVersion (WHERE UPDATE),
    #                6=ModelVersion (INSERT VALUES 1),
    #                7=CreatedAt (INSERT VALUES 2),
    #                8=Description (INSERT VALUES 3),
    #                9=ConfigJson (INSERT VALUES 4)
    params = (
        model_version,   # 1 - IF EXISTS
        now,             # 2 - UPDATE CreatedAt
        description,     # 3 - UPDATE Description
        cfg_json,        # 4 - UPDATE ConfigJson
        model_version,   # 5 - WHERE ModelVersion (UPDATE)
        model_version,   # 6 - INSERT ModelVersion
        now,             # 7 - INSERT CreatedAt
        description,     # 8 - INSERT Description
        cfg_json         # 9 - INSERT ConfigJson
    )

    conn = None
    try:
        conn = connect()
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
        cur.close()
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

# ---------------- Helpers ----------------
def align_proba_to_labels(proba, model_classes, global_classes):
    """
    Приводит матрицу вероятностей (n, m_model) к (n, m_global).
    model_classes и global_classes — массивы целых индексов классов (например, [0,1,2,...]).
    Если model_classes is None, предполагаем, что модель возвращает полный набор классов в порядке global_classes.
    Нормализует строки.
    """
    proba = np.asarray(proba)
    n = proba.shape[0]
    M = len(global_classes)
    aligned = np.zeros((n, M), dtype=float)
    if model_classes is None:
        # считаем, что модель выдаёт полный набор классов в том же порядке
        if proba.shape[1] == M:
            aligned = proba.copy()
        elif proba.shape[1] < M:
            # дополним справа нулями (безопасно, но желательна проверка)
            aligned[:, :proba.shape[1]] = proba
        else:
            aligned = proba[:, :M]
    else:
        for i, cls in enumerate(model_classes):
            # cls должен быть индексом в глобальном порядке
            if cls in global_classes:
                idx = int(np.where(global_classes == cls)[0][0])
                aligned[:, idx] = proba[:, i]
            else:
                # если класс модели не в глобальном множестве — игнорируем колонку
                continue
    # нормализация строк
    rowsum = aligned.sum(axis=1, keepdims=True)
    rowsum[rowsum == 0] = 1.0
    aligned = aligned / rowsum
    return aligned

def find_best_weights_val(probas_list, y_val, step=0.05, max_random_iters=2000, rng=42):
    """
    Ищет лучшие веса для усреднения на валидационной выборке.
    Для <=3 моделей — делаем полный grid по шагу step, иначе random search.
    Возвращает (best_weights, best_f1).
    """
    import itertools
    n_models = len(probas_list)
    best = {"f1": -1.0, "weights": None}
    if n_models == 0:
        return [], -1.0
    if n_models <= 3:
        grid_vals = np.arange(0.0, 1.0 + 1e-9, step)
        for comb in itertools.product(grid_vals, repeat=n_models):
            w = np.array(comb, dtype=float)
            s = w.sum()
            if s == 0:
                continue
            w = w / s
            proba = sum(w[i] * probas_list[i] for i in range(n_models))
            preds = np.argmax(proba, axis=1)
            f = f1_score(y_val, preds, average='macro', zero_division=0)
            if f > best["f1"]:
                best["f1"] = f
                best["weights"] = w
    else:
        rng = np.random.RandomState(rng)
        for _ in range(max_random_iters):
            w = rng.rand(n_models)
            w = w / w.sum()
            proba = sum(w[i] * probas_list[i] for i in range(n_models))
            preds = np.argmax(proba, axis=1)
            f = f1_score(y_val, preds, average='macro', zero_division=0)
            if f > best["f1"]:
                best["f1"] = f
                best["weights"] = w
    return best["weights"], best["f1"]

def model_proba_correlation_summary(probas_list, names=None):
    """
    Простая диагностика: для каждой пары моделей считаем корреляцию по максимальной вероятности.
    Возвращаем матрицу корреляций.
    """
    from scipy.stats import pearsonr
    scores = [p.max(axis=1) for p in probas_list]
    n = len(scores)
    corr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            try:
                corr[i,j] = pearsonr(scores[i], scores[j])[0]
            except Exception:
                corr[i,j] = 0.0
    if names:
        logger.info("Model correlation matrix (rows/cols = %s):\n%s", names, corr)
    else:
        logger.info("Model correlation matrix:\n%s", corr)
    return corr

def precision_at_k(y_true_binary, scores, k=100):
    order = np.argsort(scores)[::-1]
    k_used = min(k, len(order))
    topk = order[:k_used]
    tp = int(np.sum(y_true_binary[topk]))
    total_pos = int(np.sum(y_true_binary))
    prec_std = tp / max(1, k)
    prec_rel = tp / max(1, min(k, total_pos))
    return prec_std, prec_rel, tp, total_pos


def safe_stratified_folds(y, n_splits=5):
    vc = Counter(y)
    min_c = min(vc.values()) if len(vc) else 0
    if min_c < 2:
        return 1
    return max(2, min(n_splits, min_c))


def get_oof_proba_binary(model_cls, X, y_bin, model_params=None, n_splits=5):
    pos = int(np.sum(y_bin))
    if pos < 2:
        return None
    n_splits_safe = safe_stratified_folds(y_bin, n_splits=n_splits)
    if n_splits_safe < 2:
        return None
    oof = np.zeros(len(X))
    skf = StratifiedKFold(n_splits=n_splits_safe, shuffle=True, random_state=RNG)
    for tr, val in skf.split(X, y_bin):
        m = model_cls(**(model_params or {}))
        m.fit(X[tr], y_bin[tr])
        try:
            oof[val] = m.predict_proba(X[val])[:,1]
        except Exception:
            oof[val] = m.predict(X[val])
    return oof


def get_oof_thresholds_binary(model_cls, X, y_bin, model_params=None, n_splits=5, desired_precision=0.9, rank_k=100):
    pos = int(np.sum(y_bin))
    if pos < 2:
        return 0.5
    n_splits_safe = safe_stratified_folds(y_bin, n_splits=n_splits)
    if n_splits_safe < 2:
        return 0.5
    thrs = []
    skf = StratifiedKFold(n_splits=n_splits_safe, shuffle=True, random_state=RNG)
    for tr, val in skf.split(X, y_bin):
        m = model_cls(**(model_params or {}))
        try:
            m.fit(X[tr], y_bin[tr])
        except Exception:
            continue
        try:
            proba = m.predict_proba(X[val])[:,1]
        except Exception:
            proba = m.predict(X[val])
        try:
            p, r, thr = precision_recall_curve(y_bin[val], proba)
            idx = np.where(p >= desired_precision)[0]
            chosen = None
            if len(idx) > 0 and idx[0] < len(thr):
                chosen = float(thr[idx[0]])
            else:
                if len(proba) >= rank_k:
                    chosen = float(np.sort(proba)[::-1][rank_k-1])
                else:
                    f1s = 2*p*r/(p+r+1e-12)
                    best = int(np.nanargmax(f1s))
                    if best < len(thr):
                        chosen = float(thr[best])
            if chosen is None:
                chosen = 0.5
            thrs.append(chosen)
        except Exception:
            continue
    return float(np.median(thrs)) if len(thrs) > 0 else 0.5


def choose_threshold_from_oof(oof_proba, y_bin, desired_precision=0.9, rank_k=100):
    if oof_proba is None:
        return 0.5
    try:
        p, r, thr = precision_recall_curve(y_bin, oof_proba)
        idx = np.where(p >= desired_precision)[0]
        if len(idx) > 0 and idx[0] < len(thr):
            return float(thr[idx[0]])
        if len(oof_proba) >= rank_k:
            return float(np.sort(oof_proba)[::-1][rank_k-1])
        f1s = 2*p*r/(p+r+1e-12)
        best = int(np.nanargmax(f1s))
        if best < len(thr):
            return float(thr[best])
    except Exception:
        pass
    return 0.5

# ---------------- Data loading & preprocessing ----------------
def load_raw_from_db(query="SELECT * FROM WindowFeaturesExtended"):
    logger.info("Loading WindowFeaturesExtended...")
    rows = read_query(query)
    if isinstance(rows, list):
        conn = connect()
        cursor = conn.cursor()
        cursor.execute("SELECT TOP 0 * FROM WindowFeaturesExtended")
        columns = [c[0] for c in cursor.description]
        df = pd.DataFrame(rows, columns=columns)
        conn.close()
    else:
        df = rows
    logger.info(" - Loaded %d rows, %d cols", len(df), len(df.columns))
    df = df.drop_duplicates()
    logger.info(" - After dedup: %d rows", len(df))
    if 'WindowStart' in df.columns:
        df['WindowStart'] = pd.to_datetime(df['WindowStart'], errors='coerce')
    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Preparing dataset and creating features...")
    df = df.dropna(subset=["Label"])
    logger.info(" - Rows after dropping NA labels: %d", len(df))
    df['Label'] = df['Label'].astype(str).str.strip().str.lower()
    df['Label'] = df['Label'].replace({'udp-lag':'udp_lag', 'udplag':'udp_lag', 'webddos':'webddos'})

    # bytes per pkt
    if ('Bps' in df.columns) and ('Pps' in df.columns):
        df['bytes_per_pkt'] = pd.to_numeric(df['Bps'], errors='coerce') / pd.to_numeric(df['Pps'], errors='coerce').replace({0: np.nan})
        df['bytes_per_pkt'] = df['bytes_per_pkt'].fillna(0.0)

    # window-based rolling features
    if 'WindowStart' in df.columns:
        df = df.sort_values('WindowStart').reset_index(drop=True)
        for col in ['Bps', 'Pps', 'FlowCount']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
                for w in [3,5]:
                    df[f'{col}_roll_mean_{w}'] = df[col].rolling(window=w, min_periods=1).mean().fillna(0.0)
                    df[f'{col}_roll_std_{w}'] = df[col].rolling(window=w, min_periods=1).std().fillna(0.0)
        if 'Bps' in df.columns:
            for p in (10,50,90):
                df[f'Bps_roll_pct_{p}'] = df['Bps'].rolling(window=5, min_periods=1).apply(lambda x: np.percentile(x, p) if len(x)>0 else 0.0).fillna(0.0)

    # approximate additional features if available
    if {'DistinctDstIPs','DistinctSrcIPs'}.issubset(df.columns):
        df['DistinctDstPerSrc_guess'] = df['DistinctDstIPs'] / df['DistinctSrcIPs'].replace({0:1})
        df['DistinctDstPerSrc_guess'] = df['DistinctDstPerSrc_guess'].fillna(0.0)

    if {'TopDstPortCount','TotalDstPortFlows'}.issubset(df.columns):
        df['TopDstPortRatio'] = df['TopDstPortCount'] / df['TotalDstPortFlows'].replace({0:1})
        df['TopDstPortRatio'] = df['TopDstPortRatio'].fillna(0.0)

    # numeric conversion and NaN fill
    non_conv = {}
    for c in df.columns:
        if c in ['Label','WindowStart']:
            continue
        before_na = df[c].isna().sum()
        df[c] = pd.to_numeric(df[c], errors='coerce')
        after_na = df[c].isna().sum()
        if after_na - before_na > 0:
            non_conv[c] = after_na - before_na
    if non_conv:
        logger.info("Columns that produced new NaNs after to_numeric: %s", non_conv)
    df = df.fillna(0.0)
    return df


def prepare_and_save_split(df: pd.DataFrame = None, output_path=None):
    """
    Performs per-class 80/20 split, label encoding, scaling and saves:
    (X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names)
    """
    if df is None:
        df = load_raw_from_db()
    df = feature_engineer(df)

    y = df['Label']
    X = df.drop(columns=['Label'])

    # remove leak/time columns
    for tcol in ["WindowEnd","WindowStart","WindowFeaturesID"]:
        if tcol in X.columns:
            X = X.drop(columns=[tcol])
            logger.info("Removed time/leak column: %s", tcol)

    # drop constant cols
    const_cols = [c for c in X.columns if X[c].nunique() <= 1]
    if const_cols:
        logger.info("Dropping constant columns: %s", const_cols)
        X = X.drop(columns=const_cols)

    # log transform extremely skewed columns (safe)
    for col in X.select_dtypes(include=[np.number]).columns:
        try:
            if X[col].skew() > 50:
                X[col] = np.log1p(X[col] - X[col].min() + 1)
        except Exception:
            pass

    # per-class 80/20 split
    labels = y.values
    unique_labels = pd.Series(labels).unique()
    train_idx = []
    test_idx = []
    for lab in unique_labels:
        inds = np.where(labels == lab)[0]
        n = len(inds)
        if n <= 1:
            train_idx.extend(inds.tolist())
            continue
        test_count = max(1, int(np.floor(0.2 * n)))
        rng = np.random.RandomState(RNG)
        perm = rng.permutation(inds)
        test_inds = perm[:test_count]
        train_inds = perm[test_count:]
        if len(train_inds) == 0 and len(test_inds) > 0:
            train_inds = test_inds[:1]
            test_inds = test_inds[1:]
        train_idx.extend(train_inds.tolist())
        test_idx.extend(test_inds.tolist())

    train_idx = np.array(sorted(train_idx))
    test_idx = np.array(sorted(test_idx))
    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train_raw = y.iloc[train_idx].copy()
    y_test_raw = y.iloc[test_idx].copy()

    logger.info("Using per-class 80/20 stratified split (per-class).")
    logger.info(" - Per-class split -> Train: %d, Test: %d", len(X_train), len(X_test))
    logger.info("Per-class counts in train (sample): %s", dict(list(y_train_raw.value_counts().items())[:10]))
    logger.info("Per-class counts in test (sample): %s", dict(list(y_test_raw.value_counts().items())[:10]))

    all_labels = set(y.unique())
    present_train = set(y_train_raw.unique())
    present_test = set(y_test_raw.unique())
    missing_overall = all_labels - (present_train.union(present_test))
    if missing_overall:
        logger.warning("Labels present in original data but absent in both train and test: %s", missing_overall)

    label_encoder = LabelEncoder()
    label_encoder.fit(y)
    y_train = label_encoder.transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    n_classes = len(label_encoder.classes_)
    logger.info("Label classes: %s", list(label_encoder.classes_))

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    X_train = X_train[numeric_cols].astype(float)
    X_test = X_test[numeric_cols].astype(float)
    feature_names = numeric_cols
    logger.info("Using %d numeric features", len(feature_names))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    classes_present = np.unique(y_train)
    if len(classes_present) > 0:
        from sklearn.utils.class_weight import compute_class_weight
        cw = compute_class_weight('balanced', classes=classes_present, y=y_train)
        class_weight_map = dict(zip(classes_present, cw))
    else:
        class_weight_map = {}
    sample_weight = np.array([class_weight_map.get(c, 1.0) for c in y_train])
    logger.info("Class weights computed for present classes")

    out = output_path or os.path.join(OUTPUT_DIR, "train_test_split.pkl")
    with open(out, "wb") as f:
        pickle.dump((X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names), f)
    logger.info("Saved train/test split to %s", out)
    return out


def load_split(path=None):
    p = path or os.path.join(OUTPUT_DIR, "train_test_split.pkl")
    with open(p, "rb") as f:
        X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names = pickle.load(f)
    return X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names


# ---------------- Stack / OOF helpers (copied) ----------------
def get_oof_proba_mixed(models_with_feats, X_full, y, n_splits=3, rng=RNG):
    n = len(X_full)
    n_classes = len(np.unique(y))
    n_models = len(models_with_feats)
    oof_per_model = [np.zeros((n, n_classes)) for _ in range(n_models)]

    n_splits_safe = max(2, min(n_splits, safe_stratified_folds(y, n_splits)))
    skf = StratifiedKFold(n_splits=n_splits_safe, shuffle=True, random_state=rng)
    for tr_idx, val_idx in skf.split(X_full, y):
        X_tr_full, X_val_full = X_full[tr_idx], X_full[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        for i, (name, model_proto, feat_idx) in enumerate(models_with_feats):
            mm = clone(model_proto)
            try:
                if feat_idx is None:
                    Xtr = X_tr_full
                    Xval = X_val_full
                else:
                    Xtr = X_tr_full[:, feat_idx]
                    Xval = X_val_full[:, feat_idx]
            except Exception:
                Xtr = X_tr_full
                Xval = X_val_full
            try:
                mm.fit(Xtr, y_tr)
            except Exception as e:
                logger.exception("Stack OOF fit failed for %s: %s", name, e)
                continue
            try:
                proba = mm.predict_proba(Xval)
                if proba.shape[1] < n_classes:
                    pad = np.zeros((proba.shape[0], n_classes - proba.shape[1]))
                    proba = np.hstack([proba, pad])
            except Exception:
                pred = mm.predict(Xval)
                proba = np.zeros((len(pred), n_classes))
                proba[np.arange(len(pred)), pred] = 1.0
            oof_per_model[i][val_idx] = proba

    oof_stack = np.hstack(oof_per_model)
    return oof_stack, n_classes, oof_per_model


def get_oof_proba_stack(models, X, y, n_splits=3, rng=RNG):
    n = len(X)
    n_classes = len(np.unique(y))
    oof_per_model = [np.zeros((n, n_classes)) for _ in models]

    n_splits_safe = max(2, min(n_splits, safe_stratified_folds(y, n_splits)))
    skf = StratifiedKFold(n_splits=n_splits_safe, shuffle=True, random_state=rng)
    for tr_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        for i, m in enumerate(models):
            mm = clone(m)
            try:
                mm.fit(X_tr, y_tr)
            except Exception as e:
                logger.exception("Model fit failed inside OOF for model %s: %s", type(m).__name__, e)
                continue
            try:
                proba = mm.predict_proba(X_val)
                if proba.shape[1] < n_classes:
                    pad = np.zeros((proba.shape[0], n_classes - proba.shape[1]))
                    proba = np.hstack([proba, pad])
            except Exception:
                pred = mm.predict(X_val)
                proba = np.zeros((len(pred), n_classes))
                proba[np.arange(len(pred)), pred] = 1.0
            oof_per_model[i][val_idx] = proba

    oof_stack = np.hstack(oof_per_model)
    return oof_stack, n_classes


def find_thresholds_cv_safe(model, X, y, cv=3, desired_precision=0.85):
    thresholds = {}
    skf = StratifiedKFold(n_splits=max(2, min(cv, safe_stratified_folds(y, cv))), shuffle=True, random_state=RNG)
    for i in range(len(np.unique(y))):
        thresholds[i] = []
    for tr_idx, val_idx in skf.split(X, y):
        fm = clone(model)
        try:
            fm.fit(X[tr_idx], y[tr_idx])
        except Exception:
            continue
        proba = fm.predict_proba(X[val_idx])
        y_val_bin = label_binarize(y[val_idx], classes=np.arange(proba.shape[1]))
        for i in range(proba.shape[1]):
            p, r, thr = precision_recall_curve(y_val_bin[:, i], proba[:, i])
            idx = np.where(p >= desired_precision)[0]
            chosen = None
            if len(idx) > 0 and idx[0] < len(thr):
                chosen = float(thr[idx[0]])
            else:
                f1_scores = 2*p*r/(p+r+1e-12)
                best = int(np.nanargmax(f1_scores))
                chosen = float(thr[best]) if best < len(thr) else 0.5
            thresholds[i].append(chosen)
    return {i: float(np.median(thresholds[i])) if len(thresholds[i])>0 else 0.5 for i in thresholds}


# ---------------- MLP builder used in multiple places ----------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.linear_model import LogisticRegression

def build_mlp(input_dim, n_classes, lr=1e-3):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=lr), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def ovr_platt_calibrate(proba_val, y_val, proba_test, solver='lbfgs'):
    """
    One-vs-Rest Platt scaling: тренируем LogisticRegression отдельно для каждой колонки.
    Возвращает нормализованные calibrated probabilities (n_test, n_classes).
    """
    n_classes = proba_val.shape[1]
    calibrated_cols = []
    for c in range(n_classes):
        y_bin = (y_val == c).astype(int)
        X_val_col = proba_val[:, c].reshape(-1, 1)
        X_test_col = proba_test[:, c].reshape(-1, 1)
        try:
            lr = LogisticRegression(max_iter=2000, solver=solver)
            lr.fit(np.clip(X_val_col, 1e-12, 1 - 1e-12), y_bin)
            calibrated_c = lr.predict_proba(np.clip(X_test_col, 1e-12, 1 - 1e-12))[:, 1]
        except Exception:
            # fallback: оставить исходную колонку, но защитить от крайних значений
            calibrated_c = np.clip(X_test_col.ravel(), 1e-12, 1 - 1e-12)
        calibrated_cols.append(calibrated_c)
    calibrated = np.vstack(calibrated_cols).T
    row_sums = calibrated.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    calibrated = calibrated / row_sums
    return calibrated

def build_mlp_local(input_dim, n_classes, lr=1e-3):
    try:
        from models import utils as _utils
        if hasattr(_utils, "build_mlp"):
            return _utils.build_mlp(input_dim, n_classes, lr=lr)
    except Exception:
        pass
    try:
        # CPU fallback keras model
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, BatchNormalization, Dropout
        model = Sequential()
        model.add(Dense(128, activation='relu', input_shape=(input_dim,)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(n_classes, activation='softmax'))
        return model
    except Exception:
        return None

def focal_loss(gamma=2., alpha=0.25):
    import tensorflow as tf
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_true_one = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])
        prob = tf.reduce_sum(y_true_one * y_pred, axis=-1)
        loss = -alpha * (1 - prob) ** gamma * tf.math.log(tf.clip_by_value(prob, 1e-9, 1.0))
        return tf.reduce_mean(loss)
    return loss

def check_and_load_model(model_name, is_keras=False):
    model_path = os.path.join(OUTPUT_DIR, model_name)
    if os.path.exists(model_path):
        logger.info(f"Model {model_name} already exists, skipping training.")
        if is_keras:
            # Загружаем модель Keras
            model = load_model(model_path, custom_objects={'loss': focal_loss})
        else:
            # Загружаем модель, сохранённую с помощью pickle
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        return model
    return None