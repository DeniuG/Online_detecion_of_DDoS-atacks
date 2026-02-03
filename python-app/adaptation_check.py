# Исправленный day5_test_ensemble.py
# (внесены правки: сохранение/восстановление весов при реинициализации,
# безопасная загрузка Keras/TensorFlow (CPU fallback), улучшенная валидация весов,
# устойчивое выравнивание классов, устойчивое получение canonical classes и т.д.)

import logging
import os
import sys
import json
import pickle
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np

# Опционально модуль utils (если есть в вашем проекте)
try:
    import models.utils  # <- файл, где определена build_mlp_local (если есть)
    from models.utils import build_mlp_local
except Exception:
    # не критично, может быть отсутствует в тестовой среде
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("day5_test")

# Путь к папке, где сохранены модели и метаданные
OUTPUT_DIR = os.environ.get("MODELS_OUTPUT_DIR", "/data_py")

# Попытка импортировать EnsembleManager
try:
    from models.models import EnsembleManager
except Exception as e:
    logger.exception("Не удалось импортировать EnsembleManager из models.models: %s", e)
    raise

# db_client: execute/read_query (фоллбек sqlite если нет)
import db_client
execute = db_client.execute
read_query = db_client.read_query


def ensure_modelversions_table():
    try:
        sql = """
        -- T-SQL style table ensure; если выполняется в SQLite, может провалиться,
        -- поэтому оборачиваем в try/except при вызове.
        IF OBJECT_ID(N'dbo.ModelVersions', N'U') IS NULL
        BEGIN
            CREATE TABLE dbo.ModelVersions (
                ModelVersion NVARCHAR(200) PRIMARY KEY,
                CreatedAt DATETIME2,
                Description NVARCHAR(500),
                ConfigJson NVARCHAR(MAX)
            );
        END;
        """
        execute(sql)
        logger.info("ModelVersions table ensured.")
    except Exception as e:
        logger.exception("Не удалось обеспечить таблицу ModelVersions (возможно sqlite): %s", e)


# ---------------- RealModelAdapter ----------------
class RealModelAdapter:
    """
    Обёртка для реальных моделей, загруженных из pickle/keras.
    Поддерживает .predict_proba(X) -> np.ndarray и .predict(X) -> labels,
    а также .classes_ (np.array of str).
    Применяет простое масштабирование, если в metadata есть 'scaler' (mean/scale).
    """
    def __init__(self, model_obj: Any, metadata: Optional[Dict[str, Any]] = None, name: Optional[str] = None):
        self._model = model_obj
        self.meta = metadata or {}
        self.name = name or self.meta.get("model_name") or getattr(model_obj, "name", "model")
        # determine classes
        cls = None
        try:
            if self.meta.get("classes") is not None:
                cls = np.asarray([str(x) for x in self.meta.get("classes")], dtype=object)
            elif hasattr(model_obj, "classes_"):
                cls = np.asarray([str(x) for x in getattr(model_obj, "classes_")], dtype=object)
        except Exception:
            cls = None
        self.classes_ = cls if cls is not None else None

        # scaler info
        self.scaler_mean = None
        self.scaler_scale = None
        sc = self.meta.get("scaler")
        if sc and isinstance(sc, dict):
            try:
                mean = sc.get("mean")
                scale = sc.get("scale")
                if mean is not None:
                    self.scaler_mean = np.asarray(mean, dtype=float)
                if scale is not None:
                    self.scaler_scale = np.asarray(scale, dtype=float)
            except Exception:
                self.scaler_mean = None
                self.scaler_scale = None

        # expected feature count
        self.expected_n = self.meta.get("expected_n_features")
        if self.expected_n is None:
            # try to infer
            try:
                if hasattr(model_obj, "n_features_in_"):
                    self.expected_n = int(getattr(model_obj, "n_features_in_"))
            except Exception:
                self.expected_n = None

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.scaler_mean is None or self.scaler_scale is None:
            return X
        # if lengths differ, try broadcasting or truncate/pad
        try:
            if X.ndim == 1:
                X = X.reshape(1, -1)
            n_features = X.shape[1]
            mean = self.scaler_mean
            scale = self.scaler_scale
            # adjust mean/scale length to n_features
            if len(mean) != n_features:
                # truncate or pad
                if len(mean) > n_features:
                    mean = mean[:n_features]
                    scale = scale[:n_features]
                else:
                    # pad with zeros/ones
                    mean = np.concatenate([mean, np.zeros(n_features - len(mean))])
                    scale = np.concatenate([scale, np.ones(n_features - len(scale))])
            Xs = (X - mean) / (scale + 1e-12)
            return Xs
        except Exception:
            return X

    def _pad_or_truncate(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.expected_n is None:
            return X
        n_samples, n_feats = X.shape
        if n_feats == self.expected_n:
            return X
        if n_feats < self.expected_n:
            pad = np.zeros((n_samples, self.expected_n - n_feats), dtype=X.dtype)
            return np.hstack([X, pad])
        return X[:, :self.expected_n]

    def predict_proba(self, X):
        # X may be global; adapter will try to pad/truncate and scale
        try:
            X_np = np.asarray(X)
            if X_np.ndim == 1:
                X_np = X_np.reshape(1, -1)
            X_np = self._pad_or_truncate(X_np)
            X_np = self._scale(X_np)
            # call model predict_proba or fallback to predict
            if hasattr(self._model, "predict_proba"):
                p = self._model.predict_proba(X_np)
                p = np.asarray(p, dtype=float)
            else:
                preds = None
                if hasattr(self._model, "predict"):
                    preds = self._model.predict(X_np)
                    preds = np.asarray(preds)
                if preds is None:
                    # fallback zeros
                    p = np.zeros((X_np.shape[0], 1), dtype=float)
                else:
                    # convert preds to probability vector
                    if self.classes_ is not None:
                        cols = len(self.classes_)
                        p = np.zeros((X_np.shape[0], cols), dtype=float)
                        for i, pr in enumerate(preds):
                            try:
                                idx = int(np.where(self.classes_ == str(pr))[0][0])
                                p[i, idx] = 1.0
                            except Exception:
                                p[i, 0] = 1.0
                    else:
                        p = preds.reshape(-1, 1) if preds.ndim == 1 else preds
            # normalize
            if p.ndim == 1:
                p = p.reshape(-1, 1)
            s = p.sum(axis=1, keepdims=True)
            s[s == 0] = 1.0
            p = p / s
            return p
        except Exception as e:
            logger.exception("RealModelAdapter.predict_proba failed for %s: %s", getattr(self, "name", "<unknown>"), e)
            try:
                n = X_np.shape[0]
            except Exception:
                n = 0
            return np.zeros((n, 1), dtype=float)

    def predict(self, X):
        p = self.predict_proba(X)
        if p.size == 0:
            return np.array([], dtype=object)
        idx = np.argmax(p, axis=1)
        if self.classes_ is None:
            return np.array([str(i) for i in idx], dtype=object)
        return np.array([self.classes_[i] if i < len(self.classes_) else str(i) for i in idx], dtype=object)


# ---------------- ClassAligningAdapter (FIX #3) ----------------
class ClassAligningAdapter:
    """
    Wraps another adapter and aligns its predict_proba output to a canonical class ordering.
    If the wrapped adapter doesn't have classes_ defined, its single-column output is assumed
    to correspond to canonical[0]. If shapes match (columns == canonical size) we copy columns.
    Missing classes are filled with zeros; probabilities are renormalized.
    """
    def __init__(self, base_adapter, canonical_classes):
        self.base = base_adapter
        self.canonical = np.asarray([str(c) for c in canonical_classes], dtype=object)
        self.base_classes = getattr(base_adapter, "classes_", None)
        self.expected_n = getattr(base_adapter, "expected_n", None)
        # expose classes_ so higher layers can inspect
        self.classes_ = self.canonical

    def predict_proba(self, X):
        p = self.base.predict_proba(X)
        p = np.asarray(p, dtype=float) if p is not None else None
        # determine n_samples robustly
        try:
            n_samples = p.shape[0] if p is not None else np.asarray(X).shape[0]
        except Exception:
            n_samples = 0

        if p is None:
            return np.zeros((n_samples, len(self.canonical)), dtype=float)

        # Case 1: base declares classes -> map by names
        if self.base_classes is not None:
            out = np.zeros((p.shape[0], len(self.canonical)), dtype=float)
            base_cls = np.asarray([str(c) for c in self.base_classes], dtype=object)
            for i, bc in enumerate(base_cls):
                matches = np.where(self.canonical == bc)[0]
                if matches.size > 0:
                    out[:, matches[0]] = p[:, i]
                else:
                    # class not in canonical -> drop (ignored)
                    pass
            s = out.sum(axis=1, keepdims=True)
            s[s == 0] = 1.0
            out = out / s
            return out

        # Case 2: base has no classes_
        # If number of columns equals canonical length, assume same ordering
        if p.ndim == 1:
            p = p.reshape(-1, 1)
        cols = p.shape[1]
        c_len = len(self.canonical)
        if cols == c_len:
            out = p.astype(float)
            s = out.sum(axis=1, keepdims=True)
            s[s == 0] = 1.0
            out = out / s
            return out
        # If only 1 column -> map to canonical[0]
        if cols == 1:
            out = np.zeros((p.shape[0], c_len), dtype=float)
            out[:, 0] = p[:, 0]
            s = out.sum(axis=1, keepdims=True)
            s[s == 0] = 1.0
            out = out / s
            return out
        # Otherwise: map first min(cols, c_len) columns, drop extras, pad if needed
        out = np.zeros((p.shape[0], c_len), dtype=float)
        n_map = min(cols, c_len)
        out[:, :n_map] = p[:, :n_map]
        s = out.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        out = out / s
        return out

    def predict(self, X):
        p = self.predict_proba(X)
        idx = np.argmax(p, axis=1)
        return np.array([self.canonical[i] if i < len(self.canonical) else str(i) for i in idx], dtype=object)


# ---------------- helpers to load models + metadata ----------------
def load_all_model_metadata(models_dir=OUTPUT_DIR):
    meta_map = {}
    if not os.path.exists(models_dir):
        return meta_map
    for fn in os.listdir(models_dir):
        if fn.lower().endswith(".meta.json"):
            try:
                path = os.path.join(models_dir, fn)
                with open(path, "r", encoding="utf-8") as f:
                    md = json.load(f)
                base = fn[:-len(".meta.json")]
                meta_map[base] = md
            except Exception as e:
                logger.warning("Failed to read meta file %s: %s", fn, e)
    return meta_map


def try_load_model_file(path):
    """Попытаться загрузить модель: keras (.keras/.h5) или pickle; fallback to dill.
       При проблемах с TensorFlow (CUDA) пробуем повторить загрузку с CUDA_VISIBLE_DEVICES="".
    """
    if not os.path.exists(path):
        return None
    try:
        if path.endswith(".keras") or path.endswith(".h5"):
            # Первая попытка
            try:
                from tensorflow.keras.models import load_model
                m = load_model(path, compile=False)
                return m
            except Exception as e1:
                logger.warning("Первичная загрузка keras модели %s упала: %s. Попытка повторной загрузки с CPU-only.", path, e1)
                # пробуем форсировать CPU-only и повторить
                try:
                    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
                except Exception:
                    pass
                try:
                    # повторная попытка
                    from tensorflow.keras.models import load_model as load_model2
                    m = load_model2(path, compile=False)
                    return m
                except Exception as e2:
                    logger.exception("Повторная загрузка keras модели %s также не удалась: %s", path, e2)
                    return None
        else:
            with open(path, "rb") as f:
                try:
                    f.seek(0)
                    return pickle.load(f)
                except Exception as e_pickle:
                    logger.debug("pickle.load failed for %s: %s", path, e_pickle)
                    # Попробовать dill (поддерживает больше случаев сериализации)
                    try:
                        import dill
                        f.seek(0)
                        return dill.load(f)
                    except Exception as e_dill:
                        logger.exception("dill.load also failed for %s: %s", path, e_dill)
                        return None
    except Exception as e:
        logger.exception("Failed to load model file %s: %s", path, e)
        return None


def build_models_from_output_dir(models_dir=OUTPUT_DIR) -> Dict[str, Any]:
    found = {}
    meta_map = load_all_model_metadata(models_dir)
    mapping = {
        'rf.pkl': 'rf',
        'xgb_base.pkl': 'xgb_base',
        'xgb_final.pkl': 'xgb_final',
        'mlp_model.keras': 'mlp_model',
        'mlp.pkl': 'mlp',
        'meta_stack.pkl': 'meta',
    }
    if not os.path.exists(models_dir):
        return found
    # load known files first
    for fname, key in mapping.items():
        path = os.path.join(models_dir, fname)
        if os.path.exists(path):
            mobj = try_load_model_file(path)
            if mobj is not None:
                md = meta_map.get(key)
                adapter = RealModelAdapter(mobj, metadata=md, name=key)
                # check if underlying model is predictor -- but we will keep adapter which exposes predict_proba
                has_predict = hasattr(adapter._model, "predict") or hasattr(adapter._model, "predict_proba")
                if has_predict:
                    found[key] = adapter
                    logger.info("Loaded model %s from %s (adapter classes=%s expected_n=%s)", key, path, getattr(adapter, "classes_", None), adapter.expected_n)
                else:
                    logger.info("Skipped artifact %s (no predict/predict_proba)", key)
    # extra pickles: try to load but skip non-predictors
    for fn in os.listdir(models_dir):
        if not fn.endswith(".pkl"):
            continue
        if fn in mapping:
            continue
        key = fn[:-4]
        path = os.path.join(models_dir, fn)
        try:
            mobj = try_load_model_file(path)
            if mobj is None:
                continue
            md = meta_map.get(key)
            adapter = RealModelAdapter(mobj, metadata=md, name=key)
            if hasattr(adapter._model, "predict") or hasattr(adapter._model, "predict_proba"):
                found[key] = adapter
                logger.info("Loaded extra model %s from %s", key, path)
            else:
                logger.info("Skipped extra artifact %s (no predict/proba)", fn)
        except Exception:
            logger.exception("Failed loading extra model %s", fn)
    return found


# ---------------- MockModel (fallback) ----------------
class MockModel:
    def __init__(self, name: str, classes: list, prob_fn):
        self.name = name
        self.classes_ = np.array([str(c) for c in classes], dtype=object)
        self._prob_fn = prob_fn

    def predict_proba(self, X):
        return self._prob_fn(X)

    def predict(self, X):
        p = self.predict_proba(X)
        if p.ndim == 1:
            p = p.reshape(-1, 1)
        idx = np.argmax(p, axis=1)
        return np.array([self.classes_[i] if i < len(self.classes_) else str(i) for i in idx], dtype=object)


def make_prob_fn_accuracy(accuracy, classes=('BENIGN','DDoS'), seed=0):
    rng = np.random.RandomState(seed)
    cls = [str(c) for c in classes]
    def fn(X, correct_labels=None):
        n = X.shape[0]
        if correct_labels is None:
            true = rng.choice(cls, size=n, p=[0.8, 0.2])
        else:
            true = np.asarray([str(x) for x in correct_labels])
        probs = np.zeros((n, len(cls)), dtype=float)
        for i, t in enumerate(true):
            if rng.rand() < accuracy:
                j = cls.index(t) if t in cls else 0
                probs[i, j] = 0.85 + 0.15 * rng.rand()
                other = 1.0 - probs[i, j]
                if len(cls) > 1:
                    probs[i, :] += other / (len(cls) - 1)
                    probs[i, j] = probs[i, j]
            else:
                r = rng.rand(len(cls))
                probs[i, :] = r / r.sum()
        s = probs.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        probs = probs / s
        return probs
    return fn


def gen_validation_data_per_model(expected_n, n_samples=200, benign_frac=0.8, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, max(1, int(expected_n or 1)))
    n_benign = int(n_samples * benign_frac)
    labels = np.array(['BENIGN'] * n_benign + ['DDoS'] * (n_samples - n_benign), dtype=object)
    perm = rng.permutation(n_samples)
    return X[perm], labels[perm]


def print_weights(title, em: EnsembleManager):
    try:
        w = em.get_weights()
    except Exception:
        w = None
    logger.info("%s weights: %s", title, w)


def get_canonical_classes(models_map: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    Собираем объединение классов со всех адаптеров (детерминированный порядок).
    Если обнаружены BENIGN/DDoS — ставим в таком порядке.
    Иначе — сортируем лексикографически.
    """
    classes_set = []
    for ad in models_map.values():
        cl = getattr(ad, "classes_", None)
        if cl is not None and len(cl) > 0:
            for item in cl:
                s = str(item)
                if s not in classes_set:
                    classes_set.append(s)
    if not classes_set:
        return None
    # предпочтительный порядок для common кейса
    pref = ["BENIGN", "DDoS"]
    ordered = []
    for p in pref:
        if p in classes_set:
            ordered.append(p)
    # добавляем остальные в лексикографическом порядке, исключая уже добавленные
    rem = [c for c in classes_set if c not in ordered]
    rem_sorted = sorted(rem)
    ordered.extend(rem_sorted)
    return np.asarray(ordered, dtype=object)


# ---------------- Weight validation (FIX #5) ----------------
def validate_and_normalize_weights(candidate_weights: Dict[str, float], em: EnsembleManager,
                                   max_allowed_weight: float = 0.95) -> Optional[Dict[str, float]]:
    """Validate incoming weights and normalize them. Returns normalized dict for all models or None if invalid."""
    if not isinstance(candidate_weights, dict) or not candidate_weights:
        logger.error("Invalid candidate_weights: not a non-empty dict")
        return None
    known = set(em.models.keys())
    keys = set(candidate_weights.keys())
    if not keys.issubset(known):
        logger.error("Incoming weights contain unknown model keys: %s", keys - known)
        return None
    # check numeric and non-negative
    total = 0.0
    parsed = {}
    for k, v in candidate_weights.items():
        try:
            fv = float(v)
        except Exception:
            logger.error("Weight for %s is not numeric: %s", k, v)
            return None
        if np.isnan(fv) or fv < 0:
            logger.error("Invalid weight value for %s: %s", k, v)
            return None
        # if weight is substantial, ensure model provides predict_proba
        if fv > 1e-9:
            model_adapter = em.models.get(k)
            if model_adapter is None or not hasattr(model_adapter, "predict_proba"):
                logger.error("Model %s assigned positive weight but has no predict_proba", k)
                return None
        parsed[k] = fv
        total += fv
    if total <= 0.0:
        logger.error("Sum of weights <= 0: %s", total)
        return None
    # normalize provided
    normalized_partial = {k: float(v) / float(total) for k, v in parsed.items()}
    # produce full dict for all known models (missing -> 0.0)
    normalized_full = {m: 0.0 for m in known}
    for k, v in normalized_partial.items():
        normalized_full[k] = float(v)
    # final sanity: reject external updates that give > max_allowed_weight to a single model
    maxw = max(normalized_full.values()) if normalized_full else 0.0
    if maxw > max_allowed_weight:
        logger.error("Normalized weights extreme: max=%s > allowed %s. Rejecting external update.", maxw, max_allowed_weight)
        return None
    return normalized_full


def main():
    logger.info("=== Day5 ensemble adaptation test (with real models) starting ===")
    ensure_modelversions_table()

    # Попробуем загрузить реальные модели из OUTPUT_DIR
    models_loaded = build_models_from_output_dir(OUTPUT_DIR)
    if not models_loaded:
        logger.warning("No real models found in %s — falling back to MockModel trio", OUTPUT_DIR)
        fn_a = make_prob_fn_accuracy(0.90, seed=1)
        fn_b = make_prob_fn_accuracy(0.70, seed=2)
        fn_c = make_prob_fn_accuracy(0.40, seed=3)
        model_a = MockModel("model_a", ["BENIGN", "DDoS"], lambda X: fn_a(X))
        model_b = MockModel("model_b", ["BENIGN", "DDoS"], lambda X: fn_b(X))
        model_c = MockModel("model_c", ["BENIGN", "DDoS"], lambda X: fn_c(X))
        models = {"model_a": model_a, "model_b": model_b, "model_c": model_c}
        em = EnsembleManager(models=models)
        print_weights("Initial (mock)", em)
        X_val, y_val = gen_validation_data_per_model(5, n_samples=500, benign_frac=0.85, seed=10)
        accepted, details = em.apply_adaptation(X_val, y_val, min_improve=1e-4)
        logger.info("apply_adaptation returned: accepted=%s", accepted)
        print_weights("After baseline adaptation attempt (mock)", em)
        logger.info("No real models; finished mock-run.")
        return

    # If real models found, align classes to canonical set (FIX #3)
    canonical = get_canonical_classes(models_loaded)
    if canonical is not None:
        logger.info("Canonical classes detected: %s", canonical.tolist())
        # wrap adapters with ClassAligningAdapter when needed
        for name, adapter in list(models_loaded.items()):
            base_cls = getattr(adapter, "classes_", None)
            if base_cls is None:
                # wrap adapters without classes_ so output aligns to canonical
                models_loaded[name] = ClassAligningAdapter(adapter, canonical)
                logger.info("Wrapped %s with ClassAligningAdapter (no base classes)", name)
            else:
                # if ordering or set differs, wrap
                # сравниваем множества — если наборы идентичны, но порядок другой — всё равно выравниваем
                base_set = list(map(str, list(base_cls)))
                canonical_set = list(map(str, list(canonical)))
                if set(base_set) != set(canonical_set) or not np.array_equal(np.asarray(base_set, dtype=object), np.asarray(canonical_set, dtype=object)):
                    models_loaded[name] = ClassAligningAdapter(adapter, canonical)
                    logger.info("Wrapped %s with ClassAligningAdapter (aligned to canonical)", name)
    else:
        logger.info("No canonical class set could be derived; keeping adapter classes as-is.")

    # Create EnsembleManager with adapters
    em = EnsembleManager(models=models_loaded)
    print_weights("Initial (real-models)", em)

    # Prepare per-model validation sets depending on expected_n_features
    per_model_X = {}
    per_model_y = {}
    for name, adapter in models_loaded.items():
        expected = getattr(adapter, "expected_n", None) or 10  # fallback
        # стабильный seed на основе имени (deterministic within process)
        seed = abs(hash(name)) % (2**31 - 1)
        Xv, yv = gen_validation_data_per_model(expected, n_samples=500, benign_frac=0.85, seed=10 + seed % 97)
        per_model_X[name] = Xv
        per_model_y[name] = yv

    # build union dataset
    max_n = max([getattr(adapter, "expected_n", None) or 1 for adapter in models_loaded.values()])
    if canonical is not None and len(canonical) >= 2:
        rng = np.random.RandomState(999)
        n_classes = len(canonical)
        probs = np.ones(n_classes) / n_classes
        y_union = rng.choice(canonical, size=500, p=probs)
        X_union = np.random.RandomState(999).randn(500, max_n)
    else:
        X_union, y_union = gen_validation_data_per_model(max_n, n_samples=500, benign_frac=0.85, seed=999)
    accepted, details = em.apply_adaptation(X_union, y_union, min_improve=1e-4)
    logger.info("apply_adaptation returned: accepted=%s", accepted)
    if details is None:
        logger.info("details is None after apply_adaptation")
    else:
        logger.info("details keys: %s", list(details.keys()))
    print_weights("After baseline adaptation attempt (real)", em)

    # ---------- drift scenario ----------
    names = list(models_loaded.keys())
    if len(names) >= 2:
        first = names[0]
        orig_adapter = models_loaded[first]
        # сохраняем текущие веса перед реинициализацией
        try:
            prev_weights = em.get_weights()
        except Exception:
            prev_weights = None

        class DegradedAdapter:
            def __init__(self, base_adapter, drop_to_acc=0.4, seed=123):
                self.base = base_adapter
                self.drop = drop_to_acc
                self.rng = np.random.RandomState(seed)
                self.classes_ = getattr(base_adapter, "classes_", np.array(["BENIGN","DDoS"], dtype=object))
                self.expected_n = getattr(base_adapter, "expected_n", None)
            def predict_proba(self, X):
                p = self.base.predict_proba(X)
                if p is None:
                    return None
                n = p.shape[0]
                rand = self.rng.rand(n, p.shape[1])
                rand = rand / rand.sum(axis=1, keepdims=True)
                return self.drop * rand + (1.0 - self.drop) * p
            def predict(self, X):
                p = self.predict_proba(X)
                idx = np.argmax(p, axis=1)
                return np.array([self.classes_[i] if i < len(self.classes_) else str(i) for i in idx], dtype=object)

        # заменяем адаптер и реинициализируем ensemble, при этом пытаемся восстановить prev_weights
        models_loaded[first] = DegradedAdapter(orig_adapter, drop_to_acc=0.45, seed=42)
        em = EnsembleManager(models=models_loaded)  # re-init ensemble to pick updated models
        logger.info("Rebuilt ensemble with degraded adapter for %s", first)
        if prev_weights:
            try:
                # пытаемся восстановить веса (update_weights ожидает нормализованный словарь)
                em.update_weights(prev_weights, tag="reinit_preserve", notes="Restore weights after reinit")
                logger.info("Restored previous weights after reinit")
            except Exception as e:
                logger.exception("Failed to restore previous weights after reinit: %s", e)
    else:
        logger.info("Not enough models to simulate drift by degrading one; skipping degradation step.")

    # Drifted union dataset (change benign fraction, etc.)
    X_union_drift, y_union_drift = gen_validation_data_per_model(max_n, n_samples=500, benign_frac=0.6, seed=2025)
    accepted2, details2 = em.apply_adaptation(X_union_drift, y_union_drift, min_improve=1e-4)
    logger.info("apply_adaptation on drift returned: accepted=%s", accepted2)
    logger.info("drift per-model metrics: %s", details2.get('per_model_metrics') if details2 else None)
    print_weights("After drift adaptation attempt (real)", em)

    # Forcing bad external update and rollback demonstration (use validation)
    bad_weights = {name: 0.025 for name in em.models.keys()}
    last = list(em.models.keys())[-1]
    bad_weights[last] = 0.95
    logger.info("Forcing bad weights (external) -> %s", bad_weights)
    prev_weights = None
    try:
        prev_weights = em.get_weights()
    except Exception:
        prev_weights = None
    validated = validate_and_normalize_weights(bad_weights, em)
    if validated is None:
        logger.error("External bad update rejected by validator. Keeping previous weights.")
    else:
        try:
            em.update_weights(validated, tag="forced_bad_update", notes="Simulated external bad adaptation")
            logger.info("Applied external validated weights: %s", validated)
        except Exception as e:
            logger.exception("Failed to apply validated external weights: %s", e)
    print_weights("After forced bad update (real)", em)

    eval_after_forced = None
    try:
        eval_after_forced = em.evaluate_models(X_union_drift, y_union_drift)
    except Exception as e:
        logger.exception("evaluate_models failed: %s", e)
    logger.info("Metrics after forced bad update: %s", eval_after_forced)
    prev_ens_f1 = details2.get('current_f1') if details2 else None
    post_ens_f1 = eval_after_forced.get('__ensemble__', {}).get('f1') if eval_after_forced else None
    logger.info("prev_ens_f1=%s post_ens_f1=%s", prev_ens_f1, post_ens_f1)
    if prev_ens_f1 is not None and post_ens_f1 is not None and post_ens_f1 + 1e-6 < prev_ens_f1:
        logger.info("Post-update quality decreased -> performing rollback")
        ok = em.rollback()
        logger.info("Rollback applied: %s", ok)
        print_weights("After rollback (real)", em)
    else:
        logger.info("Rollback not required by quality check (real)")

    logger.info("=== Day5 ensemble adaptation test (with real models) finished ===")


if __name__ == "__main__":
    main()
