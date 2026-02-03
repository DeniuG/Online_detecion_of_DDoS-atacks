from __future__ import annotations
import sys

sys.path.append('/app')
import logging
import numpy as np
import pandas as pd
import glob
from sklearn.metrics import accuracy_score
import pickle
import threading
import lightgbm as lgb
from collections import Counter
from pathlib import Path
import traceback
import os
from datetime import datetime
from typing import Any, Dict, Optional, Tuple, List
from . import utils as utils
from models.online_model import OnlineModel
# sklearn metrics used in ensemble evaluation
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV  # Для калибровки, если нужно extend
import warnings
try:
    from tensorflow.keras.models import load_model as keras_load_model
except Exception:
    keras_load_model = None

logger = logging.getLogger("combined_fixed_models")


def _is_likely_model_obj(obj) -> bool:
    """
    Quick heuristics: model-like object should have predict or predict_proba callable.
    Also try a dry-run predict on a tiny dummy input (best-effort).
    """
    try:
        if obj is None:
            return False
        if hasattr(obj, "predict_proba") and callable(getattr(obj, "predict_proba")):
            return True
        if hasattr(obj, "predict") and callable(getattr(obj, "predict")):
            # try to call predict with a tiny input to be safer (no heavy compute)
            try:
                import numpy as np
                dummy = np.zeros((1, getattr(obj, "n_features_in_", 1)))
                # call but ignore result; protect with timeout not available — best-effort
                _ = obj.predict(dummy)
            except Exception:
                # still accept as model if predict exists (some models will error for shape mismatch)
                pass
            return True
    except Exception:
        return False
    return False


def _load_lgb_and_meta(model_path: str, meta_path: Optional[str] = None):
    """
    Загрузить lgb booster и meta (scaler/label_encoder/feature_names).
    Возвращает (adapter_model, meta_dict) или (None, None) при ошибке.
    """
    try:
        booster = lgb.Booster(model_file=model_path)
    except Exception as e:
        logger.exception("Failed to load LightGBM booster from %s: %s", model_path, e)
        return None, None
    meta = {}
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
        except Exception as e:
            logger.exception("Failed to load meta from %s: %s", meta_path, e)
    classes = meta.get("label_encoder").classes_ if meta.get("label_encoder") is not None else meta.get(
        "classes") or None
    feature_names = meta.get("feature_names")
    adapter = LightGBMBoosterAdapter(booster, classes=classes, feature_names=feature_names)
    return adapter, meta


class RiverModelAdapter:
    """
    Wraps a river model (with predict_one / predict_proba_one / learn_one) into a batch sklearn-like interface.
    NOTE: This wrapper does NOT implement incremental learn; it only uses river's predict_one/predict_proba_one for batch inference.
    """

    def __init__(self, river_model, feature_names: Optional[List[str]] = None, classes: Optional[List[str]] = None):
        self._m = river_model
        self.feature_names = feature_names
        self.classes_ = np.asarray(classes, dtype=object) if classes is not None else None

    def _row_to_dict(self, row):
        # row can be list/np.array -> map to feature dict if feature_names known
        if self.feature_names is not None and len(self.feature_names) == len(row):
            return {fn: float(v) for fn, v in zip(self.feature_names, row)}
        else:
            # fallback numeric feature names 0..n-1
            return {str(i): float(v) for i, v in enumerate(row)}

    def predict(self, X):
        X = np.asarray(X)
        out = []
        for r in X:
            try:
                d = self._row_to_dict(r)
                pred = self._m.predict_one(d)
                out.append(str(pred))
            except Exception:
                out.append(None)
        return np.array(out, dtype=object)

    def predict_proba(self, X):
        X = np.asarray(X)
        probs = []
        for r in X:
            try:
                d = self._row_to_dict(r)
                if hasattr(self._m, "predict_proba_one"):
                    pdict = self._m.predict_proba_one(d) or {}
                else:
                    # fallback: treat predict_one as deterministic -> onehot
                    lab = self._m.predict_one(d)
                    pdict = {str(lab): 1.0}
                # order columns according to self.classes_ if set, else use keys order
                if self.classes_ is not None:
                    row = [float(pdict.get(c, 0.0)) for c in self.classes_]
                else:
                    # create canonical list from keys
                    keys = list(pdict.keys())
                    row = [float(pdict.get(k, 0.0)) for k in keys]
                probs.append(row)
            except Exception:
                probs.append([1.0])  # fallback
        # pad rows to equal length and return ndarray
        maxc = max(len(r) for r in probs) if probs else 0
        arr = np.zeros((len(probs), maxc), dtype=float)
        for i, r in enumerate(probs):
            arr[i, :len(r)] = r
        return arr


OFFLINE_MODELS_DIR = os.getenv("OFFLINE_MODELS_DIR", os.path.join(os.getcwd(), "data_py"))


class LGBWrapper:
    def __init__(self, booster, meta):
        self.booster = booster
        self._meta = meta or {}
        self.scaler = self._meta.get("scaler")
        self.label_encoder = self._meta.get("label_encoder")
        self.feature_names = list(self._meta.get("feature_names", [])) if self._meta.get("feature_names") else None
        if self.label_encoder is not None:
            try:
                self.classes_ = np.asarray([str(x) for x in self.label_encoder.classes_], dtype=object)
            except Exception:
                self.classes_ = None
        else:
            self.classes_ = None

    def predict_proba(self, X):
        X_np = np.asarray(X, dtype=float)
        if self.scaler is not None:
            try:
                X_np = self.scaler.transform(X_np)
            except Exception:
                pass
        try:
            p = self.booster.predict(X_np, raw_score=False, num_iteration=getattr(self.booster, "best_iteration", None))
        except Exception:
            p = self.booster.predict(X_np)
        p = np.asarray(p)
        if p.ndim == 1:
            p = p.reshape(-1, 1)
            p = np.hstack([1.0 - p, p])
        row_sums = p.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        p = p / row_sums
        return p

    @property
    def n_features_in_(self):
        return None if self.feature_names is None else len(self.feature_names)


def get_model_feature_names(model) -> Optional[List[str]]:
    """
    Попытки извлечь список имён признаков, в том порядке, в котором модель была обучена.
    Источники:
      - sklearn: feature_names_in_ (array)
      - xgboost booster: booster.feature_names (list)
      - если нет — возвращает None
    """
    try:
        # sklearn pipeline / estimator
        fn = getattr(model, "feature_names_in_", None)
        if fn is not None:
            return [str(x) for x in list(fn)]

        # xgboost booster
        if hasattr(model, "get_booster"):
            try:
                b = model.get_booster()
                fn = getattr(b, "feature_names", None)
                if fn:
                    return [str(x) for x in list(fn)]
            except Exception:
                pass

        # maybe wrapper with metadata
        if isinstance(model, dict):
            for k in ('feature_names', 'feature_names_in_', 'fnames'):
                if k in model:
                    try:
                        v = model[k]
                        return [str(x) for x in list(v)]
                    except Exception:
                        continue
    except Exception:
        pass
    return None


def _to_str_array(arr) -> np.ndarray:
    """Привести метки/предсказания к массиву строк (без изменения исходного массива)."""
    a = np.asarray(arr)
    if a.size == 0:
        return np.array([], dtype=object)
    a = a.ravel()
    return np.array([str(x) for x in a], dtype=object)


# безопасный pad/truncate для numpy-матриц (2D)
def pad_or_truncate_X_numpy(X: np.ndarray, target_n: Optional[int]) -> np.ndarray:
    """Pad/truncate 2D numpy array to target_n columns. If target_n is None -> return X."""
    if target_n is None:
        return X
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n_samples, n_features = X.shape
    if n_features == target_n:
        return X
    if n_features < target_n:
        pad = np.zeros((n_samples, target_n - n_features), dtype=X.dtype)
        return np.hstack([X, pad])
    return X[:, :target_n]


# попытка извлечь "labels/classes" из модели
def _get_model_class_labels(model) -> Optional[np.ndarray]:
    try:
        # sklearn-like
        if hasattr(model, "classes_"):
            return np.asarray([str(x) for x in getattr(model, "classes_")], dtype=object)
        # keras-wrapper (в твоём файле KerasModelSklearnAdapter хранит classes_)
        if hasattr(model, "classes_"):
            return np.asarray([str(x) for x in getattr(model, "classes_")], dtype=object)
        # xgboost sklearn wrapper обычно имеет classes_ если был обучен для классификации
        if hasattr(model, "classes"):
            return np.asarray([str(x) for x in getattr(model, "classes")], dtype=object)
    except Exception:
        pass
    return None


def _align_label_arrays_force_str(y_true: Iterable, y_pred: Iterable) -> Tuple[np.ndarray, np.ndarray]:
    """
    Надёжный способ: приводим оба массива к строкам и возвращаем numpy-arrays.
    Это простой и безопасный путь для вычисления f1/precision/recall при
    неизвестной несовместимости представлений меток.
    """
    return _to_str_array(y_true), _to_str_array(y_pred)


def _unwrap_model(obj):
    """
    Если obj — словарь (pipeline, dict с метаданными), пытаемся извлечь реальную модель:
    проверим стандартные ключи, затем все значения — если у значения есть .predict(), вернём его.
    Иначе вернём исходный объект.
    """
    try:
        if hasattr(obj, "predict"):
            return obj
        if isinstance(obj, dict):
            # common keys where estimator might be stored
            common = ('estimator', 'model', 'clf', 'classifier', 'best_estimator_', 'pipeline', 'steps')
            for k in common:
                if k in obj:
                    v = obj[k]
                    if hasattr(v, "predict"):
                        return v
                    # if pipeline-like list under 'steps'
                    if k == 'steps' and isinstance(v, (list, tuple)):
                        # try to find last step that has predict
                        for name, step in reversed(v):
                            if hasattr(step, "predict"):
                                return step
            # else try any value
            for v in obj.values():
                if hasattr(v, "predict"):
                    return v
    except Exception:
        pass
    return obj


def get_expected_n_features_for_model(model):
    """Return int or None. Handles sklearn, xgboost, keras."""
    # sklearn
    try:
        fn = getattr(model, "n_features_in_", None)
        if fn is not None:
            return int(fn)
    except Exception:
        pass
    try:
        # some sklearn models
        fn = getattr(model, "feature_names_in_", None)
        if fn is not None:
            try:
                return int(len(fn))
            except Exception:
                pass
    except Exception:
        pass
    # xgboost: if fitted via sklearn API it has n_features_in_
    try:
        fn = getattr(model, "get_booster", None)
        if fn:
            # try to inspect the booster feature_names
            b = model.get_booster()
            fns = getattr(b, "feature_names", None)
            if fns:
                return int(len(fns))
    except Exception:
        pass
    # keras: inspect input_shape
    try:
        inp = getattr(model, "input_shape", None)
        if inp:
            # input_shape can be (None, n_features) or (n_features,)
            if isinstance(inp, tuple):
                return int(inp[-1]) if inp[-1] is not None else None
            if isinstance(inp, (list, tuple)):
                return int(inp[-1]) if inp[-1] is not None else None
    except Exception:
        pass
    # fallback none
    return None


def get_model_classes(model):
    """Return list of class labels as strings, or None."""
    try:
        cls = getattr(model, "classes_", None)
        if cls is not None:
            return [str(x) for x in list(cls)]
    except Exception:
        pass
    # xgboost wrapper (sklearn API) should have classes_ too, try booster attrs
    try:
        if hasattr(model, "get_booster"):
            # sometimes class info stored externally; fallback to numeric indices
            return None
    except Exception:
        pass
    # Keras: classes usually not available; must be loaded from a side file
    return None


def _align_label_arrays(y_true: Iterable, y_pred: Iterable):
    """
    Возвращает (y_true_aligned, y_pred_aligned).
    Попытка: если оба можно безопасно привести к числу -> приводим к int (или float),
    иначе приводим оба к str.
    Это защищает sklearn.metrics от ошибки смешанных типов.
    """
    import numpy as _np

    yt = _np.asarray(y_true)
    yp = _np.asarray(y_pred)

    # try numeric conversion
    def try_float(arr):
        try:
            return _np.array(arr, dtype=float), True
        except Exception:
            return None, False

    yt_num, ok1 = try_float(yt)
    yp_num, ok2 = try_float(yp)

    if ok1 and ok2:
        # prefer integer when values are integer-like
        if _np.allclose(yt_num, _np.round(yt_num)) and _np.allclose(yp_num, _np.round(yp_num)):
            return yt_num.astype(int), yp_num.astype(int)
        return yt_num, yp_num

    # fallback to strings
    try:
        yt_s = _np.array([str(x) for x in yt])
        yp_s = _np.array([str(x) for x in yp])
        return yt_s, yp_s
    except Exception:
        # last-resort: return original numpy arrays
        return yt, yp

# ------------------ Per-model ArrayScaler helper ------------------
class ArrayScaler:
    """
    Легковесный заменитель sklearn StandardScaler для хранения mean/scale и вызова transform.
    Используется для безопасного применения per-model scaler, либо для срезания/паддинга входа.
    """
    def __init__(self, mean: List[float], scale: List[float]):
        self.mean_ = np.asarray(mean, dtype=float)
        self.scale_ = np.asarray(scale, dtype=float)
        if self.mean_.shape != self.scale_.shape:
            raise ValueError("mean and scale length mismatch")
        self.n_features_in_ = int(self.mean_.shape[0])

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n_in = X.shape[1]
        if n_in != self.n_features_in_:
            if n_in > self.n_features_in_:
                X = X[:, : self.n_features_in_]
                logging.getLogger("combined_fixed_models").info(
                    "ArrayScaler.transform: slicing input from %d -> %d", n_in, self.n_features_in_
                )
            else:
                pad = np.zeros((X.shape[0], self.n_features_in_ - n_in), dtype=float)
                X = np.hstack([X, pad])
                logging.getLogger("combined_fixed_models").info(
                    "ArrayScaler.transform: padding input from %d -> %d", n_in, self.n_features_in_
                )
        scale_safe = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return (X - self.mean_) / scale_safe

def safe_load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        try:
            return joblib.load(path)
        except Exception:
            raise

# ---------------- KerasSklearnWrapper ----------------
class KerasModelSklearnAdapter(ClassifierMixin):
    """
    Адаптер, совместимый со sklearn API и sklearn.clone:
      - поддерживает два режима:
        1) prefit: передали keras_model (уже обучённый) -> использует predict/predict_proba напрямую
        2) build_fn: передали функцию build_fn(input_dim, n_classes, **kwargs) -> будет строить/обучать keras внутри fit

    Поддерживаемые параметры:
      - keras_model: готовая keras Model (optional)
      - build_fn: callable(input_dim, n_classes, **build_kwargs) -> keras.Model
      - input_dim, n_classes, epochs, batch_size, lr, verbose, class_weight
    Реализованы get_params / set_params для корректной работы sklearn.clone.
    """

    def __init__(self, keras_model=None, build_fn=None, input_dim=None, n_classes=None,
                 epochs=10, batch_size=32, lr=1e-3, verbose=0, class_weight=None, **build_kwargs):
        self.keras_model = keras_model
        self.build_fn = build_fn
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr) if lr is not None else None
        self.verbose = int(verbose)
        self.class_weight = class_weight
        self.build_kwargs = build_kwargs or {}
        self._is_fitted = False
        # model_ будет установлен после fit (или если передан prefit keras_model - сразу)
        if self.keras_model is not None:
            self.model_ = self.keras_model
            # попытка определить classes_
            try:
                # если сеть была сохранена с атрибутом classes_ (маловероятно) — оставить
                self.classes_ = getattr(self, 'classes_', None)
            except Exception:
                self.classes_ = None
            self._is_fitted = True

    def get_params(self, deep=True):
        # возвращаем только серийные параметры (callable build_fn включаем как ссылку)
        return {
            "keras_model": self.keras_model,
            "build_fn": self.build_fn,
            "input_dim": self.input_dim,
            "n_classes": self.n_classes,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "verbose": self.verbose,
            "class_weight": self.class_weight,
            **self.build_kwargs
        }

    def set_params(self, **params):
        for k, v in params.items():
            if k in ("keras_model", "build_fn", "input_dim", "n_classes", "epochs", "batch_size", "lr", "verbose",
                     "class_weight"):
                setattr(self, k, v)
            else:
                # всё остальное считаем build_kwarg
                self.build_kwargs[k] = v
        return self

    def fit(self, X, y=None):
        # X: array-like (n_samples, n_features)
        if X is not None:
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            self.n_features_in_ = X.shape[1]

        if y is not None:
            y = np.asarray(y)
            # определяем классы из y, если не заданы
            if getattr(self, 'classes_', None) is None:
                self.classes_ = np.unique(y).astype(int) if y.dtype.kind in 'iu' else np.unique(y)
            self.n_classes_ = len(self.classes_)

        # Если передан build_fn, создаём модель и обучаем
        if self.build_fn is not None:
            if self.input_dim is None and X is not None:
                self.input_dim = X.shape[1]
            # call build_fn(input_dim, n_classes, **build_kwargs) — многие проекты ожидают такую сигнатуру
            try:
                model = self.build_fn(self.input_dim,
                                      self.n_classes if self.n_classes is not None else getattr(self, 'n_classes_',
                                                                                                None), lr=self.lr,
                                      **(self.build_kwargs or {}))
            except TypeError:
                # гибкость: если build_fn не принимает lr, пробуем без него
                model = self.build_fn(self.input_dim,
                                      self.n_classes if self.n_classes is not None else getattr(self, 'n_classes_',
                                                                                                None),
                                      **(self.build_kwargs or {}))
            # fit only if X and y provided
            if X is not None and y is not None:
                # Keras expects one-hot or integer labels depending on loss; мы передаём y как есть
                fit_kwargs = {'epochs': self.epochs, 'batch_size': self.batch_size, 'verbose': self.verbose}
                if self.class_weight is not None:
                    fit_kwargs['class_weight'] = self.class_weight
                model.fit(X, y, **fit_kwargs)
            self.model_ = model
            self._is_fitted = True
        else:
            # нет build_fn — предполагаем, что keras_model был передан и уже prefit
            if getattr(self, 'model_', None) is None and getattr(self, 'keras_model', None) is not None:
                self.model_ = self.keras_model
                self._is_fitted = True
            # если модели нет — ничего делать не будем, но отметим фит (позже при predict будет ошибка)
        return self

    def predict_proba(self, X):
        """
        Robust predict_proba for Keras adapter:
         - ensure X is 2D numpy
         - infer expected input width (input_dim / model_.input_shape / first layer weights)
         - pad/truncate to expected width
         - cast to float32 and call model_.predict(...)
         - postprocess to produce proper probability matrix
        """
        if not getattr(self, '_is_fitted', False):
            raise RuntimeError("KerasModelSklearnAdapter: model not fitted")

        # coerce to numpy 2D
        X_np = np.asarray(X)
        if X_np.ndim == 1:
            X_np = X_np.reshape(-1, 1)

        # --- infer expected input width (best-effort) ---
        expected_n = None
        try:
            # 1) explicit input_dim set on adapter
            if getattr(self, "input_dim", None) is not None:
                expected_n = int(self.input_dim)

            # 2) try adapter's n_features_in_ (set during fit)
            if expected_n is None and getattr(self, "n_features_in_", None) is not None:
                expected_n = int(self.n_features_in_)

            # 3) inspect underlying keras model
            if expected_n is None and getattr(self, "model_", None) is not None:
                m = self.model_
                # input_shape can be (None, n) or list/tuple of shapes
                ish = getattr(m, "input_shape", None)
                if ish is not None:
                    try:
                        if isinstance(ish, tuple) and len(ish) >= 2 and isinstance(ish[-1], int):
                            expected_n = int(ish[-1])
                        elif isinstance(ish, (list, tuple)) and len(ish) > 0:
                            first = ish[0]
                            if isinstance(first, tuple) and len(first) >= 2 and isinstance(first[-1], int):
                                expected_n = int(first[-1])
                    except Exception:
                        expected_n = expected_n

                # fallback: try to read first Dense layer weights shape -> (in_dim, out_dim)
                if expected_n is None:
                    try:
                        layers = getattr(m, "layers", None)
                        if layers and len(layers) > 0:
                            w0 = layers[0].get_weights()
                            if w0 and isinstance(w0, list) and len(w0) > 0:
                                shape0 = getattr(w0[0], "shape", None)
                                if shape0 is not None and len(shape0) >= 1:
                                    expected_n = int(shape0[0])
                    except Exception:
                        expected_n = expected_n
        except Exception:
            expected_n = expected_n

        # --- align features to expected_n if known ---
        try:
            if expected_n is not None:
                X_np = pad_or_truncate_X_numpy(X_np, expected_n)
        except Exception:
            # if pad/truncate fails, continue with raw X_np (we'll try to call predict and catch errors)
            pass

        # ensure float32 for Keras
        try:
            X_np = X_np.astype(np.float32)
        except Exception:
            try:
                X_np = X_np.astype(np.float64).astype(np.float32)
            except Exception:
                # last resort: create zeros with expected_n
                if expected_n is not None:
                    X_np = np.zeros((X_np.shape[0], expected_n), dtype=np.float32)

        # call predict (with retries: if fails due to shape - try to pad/truncate differently)
        try:
            out = np.asarray(self.model_.predict(X_np, verbose=0))
        except Exception as e:
            # try a safer fallback: if expected_n is None, attempt to infer from model and retry
            try:
                if expected_n is None and getattr(self, "model_", None) is not None:
                    # attempt to infer again more aggressively from model layers
                    try:
                        layers = getattr(self.model_, "layers", None)
                        if layers and len(layers) > 0:
                            w0 = layers[0].get_weights()
                            if w0 and isinstance(w0, list) and len(w0) > 0:
                                shape0 = getattr(w0[0], "shape", None)
                                if shape0 is not None and len(shape0) >= 1:
                                    expected_n = int(shape0[0])
                    except Exception:
                        expected_n = expected_n
                if expected_n is not None:
                    X_try = pad_or_truncate_X_numpy(X_np, expected_n)
                    X_try = X_try.astype(np.float32)
                    out = np.asarray(self.model_.predict(X_try, verbose=0))
                else:
                    raise
            except Exception:
                # re-raise original for visibility
                logger.exception("KerasModelSklearnAdapter: model.predict failed (shape mismatch?) - %s", e)
                raise

        # ensure 2D
        if out.ndim == 1:
            out = out.reshape(-1, 1)

        # handle single-output sigmoid for binary case
        if out.shape[1] == 1 and getattr(self, 'n_classes_', None) == 2:
            p = out[:, 0]
            out = np.vstack([1.0 - p, p]).T

        # if we know n_classes_, pad/trim columns to that count
        if getattr(self, 'n_classes_', None) is not None:
            k = int(self.n_classes_)
            if out.shape[1] < k:
                pad = np.zeros((out.shape[0], k - out.shape[1]), dtype=out.dtype)
                out = np.hstack([out, pad])
            elif out.shape[1] > k:
                out = out[:, :k]

        # normalize rows (avoid division by zero)
        row_sums = out.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        out = out / row_sums

        return out

    def decision_function(self, X):
        proba = self.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        # если есть classes_ — вернуть их
        if getattr(self, 'classes_', None) is not None:
            try:
                return np.asarray(self.classes_)[idx]
            except Exception:
                return idx
        return idx

class EnsembleManager:
    numeric_to_name = {
        "0": "benign",
        "1": "drdos_dns",
        "2": "drdos_ldap",
        "3": "drdos_mssql",
        "4": "drdos_netbios",
        "5": "drdos_ntp",
        "6": "drdos_snmp",
        "7": "drdos_ssdp",
        "8": "drdos_udp",
        "9": "ldap",
        "10": "mssql",
        "11": "netbios",
        "12": "portmap",
        "13": "syn",
        "14": "tftp",
        "15": "udp",
        "16": "udp_lag",
        "17": "webddos"
    }
    def __init__(self, models: Dict[str, Any], initial_weights: Optional[Dict[str, float]] = None):
        self.models: Dict[str, Any] = dict(models)
        self.label_mappings: Dict[str, Dict[str, str]] = {}
        self.default_label_mapping: Dict[str, str] = {}
        self.global_label_names: Dict[str, str] = {}
        self.meta = {}  # ADDED: To store meta if extracted
        fixed_model_names = []  # ADDED: Track names from nested 'models'
        # ADDED: Extract nested models and meta
        if 'models' in self.models and isinstance(self.models['models'], dict):
            for sub_name, sub_model in self.models['models'].items():
                self.models[sub_name] = sub_model  # Move to top-level
            fixed_model_names = list(self.models['models'].keys())
            del self.models['models']  # Remove the nested dict
            logger.info("Extracted sub-models from 'models' key: %s", fixed_model_names)
        if 'meta' in self.models and isinstance(self.models['meta'], dict):
            self.meta = self.models['meta']
            del self.models['meta']  # Remove the nested dict
            logger.info("Set self.meta from 'meta' key")
        # ADDED: Attach global scaler and label encoder from meta if present
        if '_global_scaler' in self.meta:
            self.scaler = self.meta['_global_scaler']
            logger.info("Attached global scaler from meta")
        if '_label_encoder' in self.meta:
            self.label_encoder = self.meta['_label_encoder']
            logger.info("Attached label encoder from meta")
        if initial_weights is None:
            w = 1.0 / max(1, len(self.models))
            self.weights: Dict[str, float] = {name: float(w) for name in self.models.keys()}
        else:
            self.weights = {}  # ADDED: Build weights step-by-step
            temp_weights = dict(initial_weights)  # Copy to modify
            # ADDED: Distribute 'models' weight among fixed sub-models
            if 'models' in temp_weights:
                w_group = temp_weights.pop('models')
                n_fixed = len([n for n in fixed_model_names if n in self.models])
                if n_fixed > 0:
                    w_each = w_group / n_fixed
                    for fn in fixed_model_names:
                        if fn in self.models:
                            self.weights[fn] = w_each
                logger.info("Distributed 'models' weight (%.4f) among %d sub-models", w_group, n_fixed)
            # ADDED: Ignore 'meta' in weights (not a model)
            if 'meta' in temp_weights:
                del temp_weights['meta']
                logger.info("Ignored 'meta' in weights (not a model)")
            # ADDED: Add remaining weights (e.g., 'river_model')
            for k, v in temp_weights.items():
                if k in self.models:
                    self.weights[k] = v
            # Normalize
            s = float(sum(self.weights.values())) if sum(self.weights.values()) != 0 else 1.0
            self.weights = {k: float(v) / s for k, v in self.weights.items()}
        self._history: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._active_version: Optional[str] = None
        self._previous_version: Optional[str] = None
        self._canary_info: Optional[Dict[str, Any]] = None
        self._global_classes: Optional[List[str]] = None
        self.last_accuracy = 0.0
        self._cached_pred_key: Optional[str] = None
        self._cached_pred: Optional[np.ndarray] = None
        self.use_river_model = True  # FIXED: Set to True to include online model and reduce bias
        self.seen_unknown = set()  # FIXED: To log unique unknown labels only
        clean_models = {}
        for name, m in self.models.items():
            if _is_likely_model_obj(m):
                clean_models[name] = m
            else:
                logger.info("EnsembleManager.__init__: skipping non-model entry %s (type=%s)", name, type(m))
        self.models = clean_models
        for name, m in list(self.models.items()):
            try:
                if hasattr(m, "_label_mapping") and isinstance(getattr(m, "_label_mapping"), dict):
                    self.register_label_mapping(name, getattr(m, "_label_mapping"))
            except Exception:
                logger.debug("Auto-register label_mapping failed for model %s", name)
        logger.info("EnsembleManager initialized: models=%s weights=%s", list(self.models.keys()), self.weights)

    @staticmethod
    def _normalize_label_str(val: Any) -> Optional[str]:
        try:
            if val is None:
                return None
            s = str(val).strip()
            if s == "":
                return None
            try:
                f = float(s)
                if f.is_integer():
                    s = str(int(f))
            except ValueError:
                pass
            s = s.replace("-", "_").replace(" ", "_")
            import re
            s = re.sub(r"[^0-9A-Za-z_]", "", s)
            s = s.lower()
            if s in ("udplag", "udplag", "udplag_"):
                return "udp_lag"
            if s in ("udp lag",):
                return "udp_lag"
            if s == "string":
                return None
            return s
        except Exception:
            return None

    def _normalize_label(self, val: Any) -> str:
        original_val = str(val)  # ADDED: Log original value for debug
        norm = self._normalize_label_str(val)
        if norm is None:
            logger.warning("Normalized label None for original: %s", original_val)  # ADDED: Log original
            return "unknown"
        if norm.isdigit():
            if norm in self.numeric_to_name:
                return self.numeric_to_name[norm]
            else:
                if norm not in self.seen_unknown:  # FIXED: Log unique only
                    self.seen_unknown.add(norm)
                    logger.warning("Unknown numeric label %s (original: %s) — treated as 'unknown'", norm, original_val)  # ADDED: Original val
                return "unknown"  # FIXED: Change to 'unknown' to avoid bias, filter in valid_idx
        return norm

    def register_label_mapping(self, model_name: str, mapping: Dict[str, str]) -> None:
        try:
            if not isinstance(mapping, dict):
                raise ValueError("mapping must be dict")
            norm_map: Dict[str, str] = {}
            for k, v in mapping.items():
                kn = self._normalize_label_str(k) or str(k).strip().lower()
                vn_raw = v
                vn = self._normalize_label_str(vn_raw) or str(vn_raw).strip().lower()
                if vn is None or vn == "string":
                    continue
                if isinstance(vn, str) and vn.isdigit():
                    vn = self.numeric_to_name.get(vn, vn)
                norm_map[kn] = vn
            self.label_mappings[model_name] = norm_map
            logger.info("Registered label mapping for model %s: %s", model_name,
                        {k: self.label_mappings[model_name][k] for k in list(self.label_mappings[model_name])[:20]})
            if 'benign' not in norm_map.values() or 'webddos' not in norm_map.values():
                logger.warning("Label mapping for %s misses key classes like 'benign' or 'webddos' — potential mismatch", model_name)
        except Exception as e:
            logger.exception("Failed register_label_mapping for %s: %s", model_name, e)

    def set_global_label_names(self, mapping: Dict[str, str]) -> None:
        try:
            if not isinstance(mapping, dict):
                raise ValueError("mapping must be dict")
            norm_global: Dict[str, str] = {}
            for k, v in mapping.items():
                kn = self._normalize_label_str(k) or str(k).strip().lower()
                if kn != "string":
                    norm_global[kn] = str(v)
            self.global_label_names = norm_global
            logger.info("Set global label names (normalized): %s", list(self.global_label_names.items())[:20])
        except Exception as e:
            logger.exception("Failed set_global_label_names: %s", e)

    def _process_model_labels(self, model_name: str, cls: List[str]) -> List[str]:
        """
        Normalize / map model's class labels into canonical names.
        Safeguards:
          - only map numeric indices via numeric_to_name if the numeric key exists there
          - avoid silently returning digits or 'string'
          - if mapping produces empty set, fallback to normalized original labels (excluding 'string')
        """
        mapping = self.label_mappings.get(model_name, {})
        out: List[str] = []
        for c in cls:
            raw = str(c)
            norm = self._normalize_label_str(raw) or raw.strip().lower()
            # first try explicit mapping provided for this model
            mapped = mapping.get(norm, mapping.get(raw.strip().lower(), None))
            if mapped is None:
                # if the normalized form looks numeric, only map it if numeric_to_name has it
                if norm and norm.isdigit():
                    mapped = self.numeric_to_name.get(norm, None)
                else:
                    # keep normalized string as-is
                    mapped = norm
            # skip invalid tokens
            if mapped is None or mapped == "string":
                continue
            # if someone left a digit string (rare) — convert only if found in numeric_to_name
            if isinstance(mapped, str) and mapped.isdigit():
                mapped = self.numeric_to_name.get(mapped, None)
                if mapped is None:
                    continue
            out.append(mapped)

        # fallback: if out became empty -> try to use normalized original cls (exclude 'string')
        if not out:
            fallback = []
            for c in cls:
                n = self._normalize_label_str(c) or str(c).strip().lower()
                if n and n != "string":
                    # if digit -> try numeric mapping, else keep
                    if n.isdigit():
                        mapped_n = self.numeric_to_name.get(n)
                        if mapped_n:
                            fallback.append(mapped_n)
                        else:
                            # unknown numeric -> keep 'unknown' to avoid accidental mapping
                            fallback.append("unknown")
                    else:
                        fallback.append(n)
            # dedupe while preserving order
            seen = set()
            out = [x for x in fallback if not (x in seen or seen.add(x))]

        if len(set(out)) == 1 and 'webddos' in out:
            logger.warning("All labels for model %s processed to 'webddos' — bias detected, not majority class",
                           model_name)
        return out

    def _predict_proba_model(self, model, X, global_feature_names: Optional[List[str]] = None) -> Tuple[
        np.ndarray, np.ndarray]:
        try:
            X_np = np.asarray(X)
            if X_np.ndim == 1:
                X_np = X_np.reshape(1, -1)
            n_samples = X_np.shape[0]
            is_river_like = getattr(model, "_is_river_adapter", False) or \
                            (hasattr(model, "model") and getattr(model, "model", None) is not None and hasattr(
                                model.model, "predict_proba_one")) or \
                            (hasattr(model, "predict_one") and not hasattr(model, "predict_proba"))
            if is_river_like:
                feature_names = getattr(model, "feature_names", None) or getattr(model, "_feature_names",
                                                                                 None) or global_feature_names
                if feature_names is None:
                    feature_names = [f"f{i}" for i in range(X_np.shape[1])]
                probas_list = []
                classes_set = set()
                for r in range(n_samples):
                    row = X_np[r]
                    d = {}
                    for i, fname in enumerate(feature_names):
                        try:
                            d[fname] = float(row[i]) if i < len(row) else 0.0
                        except Exception:
                            d[fname] = row[i] if i < len(row) else 0.0
                    try:
                        feat = model._to_feature_dict(d)
                    except Exception:
                        feat = d
                    proba_dict = {}
                    try:
                        if hasattr(model.model, "predict_proba_one"):
                            proba_dict = model.model.predict_proba_one(feat) or {}
                        elif hasattr(model, "predict_proba_one"):
                            proba_dict = model.predict_proba_one(feat) or {}
                        elif hasattr(model.model, "predict_one"):
                            pred = model.model.predict_one(feat)
                            proba_dict = {str(pred): 1.0} if pred is not None else {}
                        elif hasattr(model, "predict_one"):
                            pred = model.predict_one(feat)
                            proba_dict = {str(pred): 1.0} if pred is not None else {}
                    except Exception:
                        try:
                            if hasattr(model.model, "predict_one"):
                                pred = model.model.predict_one(feat)
                                proba_dict = {str(pred): 1.0} if pred is not None else {}
                        except Exception:
                            proba_dict = {}
                    proba_dict = {str(k): float(v) for k, v in (proba_dict.items() if proba_dict else []) if
                                  str(k) != "string"}
                    probas_list.append(proba_dict)
                    for k in proba_dict.keys():
                        classes_set.add(str(k))
                if not classes_set:
                    return np.zeros((n_samples, 1), dtype=float), np.array(['0'], dtype=object)
                def _ckey(x):
                    try:
                        return (0, int(x))
                    except Exception:
                        return (1, x)
                cls_sorted = np.array(sorted(list(classes_set), key=_ckey), dtype=object)
                p = np.zeros((n_samples, len(cls_sorted)), dtype=float)
                label_to_idx = {lab: ii for ii, lab in enumerate(cls_sorted)}
                for i, dct in enumerate(probas_list):
                    for lab, pr in dct.items():
                        s_lab = str(lab)
                        if s_lab in label_to_idx:
                            try:
                                p[i, label_to_idx[s_lab]] = float(pr)
                            except Exception:
                                p[i, label_to_idx[s_lab]] = 0.0
                row_sums = p.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1.0
                p = p / row_sums
                pred_classes = np.argmax(p, axis=1)
                dist = Counter(cls_sorted[pred_classes])
                if len(dist) == 1 and 'webddos' in dist:
                    logger.warning("River-like model predicts only 'webddos' for all %d samples — bias, not majority", n_samples)
                return p, cls_sorted
            model_fn = None
            try:
                model_fn = getattr(model, "feature_names", None) or getattr(model, "_feature_names", None)
            except Exception:
                model_fn = None
            X_for_model = None
            try:
                if global_feature_names is not None and model_fn is not None:
                    g_index = {str(n): i for i, n in enumerate(global_feature_names)}
                    cols_idx = [g_index.get(str(fn), None) for fn in model_fn]
                    available_idx = [i for i in cols_idx if i is not None]
                    if available_idx:
                        X_avail = X_np[:, available_idx]
                        final_cols = []
                        pos_map = {i: j for j, i in enumerate(available_idx)}
                        for idx in cols_idx:
                            if idx is None:
                                final_cols.append(np.zeros((n_samples, 1), dtype=X_np.dtype))
                            else:
                                final_cols.append(X_avail[:, pos_map[idx]].reshape(-1, 1))
                        X_for_model = np.hstack(final_cols) if final_cols else np.zeros((n_samples, 0))
            except Exception as e:
                logger.debug("Feature mapping failed: %s", e)
            if X_for_model is None:
                target_n = get_expected_n_features_for_model(model)
                if target_n is not None and X_np.shape[1] != target_n:
                    X_for_model = pad_or_truncate_X_numpy(X_np, target_n)
                else:
                    X_for_model = X_np
            if hasattr(model, "predict_proba") and callable(getattr(model, "predict_proba")):
                p = np.asarray(model.predict_proba(X_for_model))
            else:
                if hasattr(model, "predict") and callable(getattr(model, "predict")):
                    preds = np.asarray(model.predict(X_for_model)).flatten()
                    cls = None
                    if hasattr(model, "classes_"):
                        try:
                            cls = np.array([str(x) for x in model.classes_ if str(x) != "string"], dtype=object)
                        except Exception:
                            cls = None
                    if cls is None or len(cls) == 0:
                        unique_preds = [str(x) for x in np.unique(preds) if str(x) != "string"]
                        try:
                            unique_preds = sorted(unique_preds, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
                        except Exception:
                            unique_preds = sorted(unique_preds)
                        cls = np.array(unique_preds, dtype=object) if unique_preds else np.array(['0'], dtype=object)
                    label_to_idx = {lab: ii for ii, lab in enumerate(cls)}
                    p = np.zeros((n_samples, len(cls)), dtype=float)
                    for i, pr in enumerate(preds):
                        s = str(pr)
                        idx = label_to_idx.get(s, 0)
                        p[i, idx] = 1.0
                else:
                    return np.zeros((n_samples, 1), dtype=float), np.array(['0'], dtype=object)
            if p.ndim == 1:
                p = p.reshape(-1, 1)
            if p.size == 0:
                return np.zeros((n_samples, 1), dtype=float), np.array(['0'], dtype=object)
            cls = None
            try:
                if hasattr(model, "classes_"):
                    cls = np.array([str(x) for x in model.classes_ if str(x) != "string"], dtype=object)
            except Exception:
                cls = None
            if cls is None:
                cls = np.array([str(i) for i in range(p.shape[1])], dtype=object)
            if p.shape[1] == 1 and len(cls) == 2:
                try:
                    p = np.hstack([1.0 - p, p])
                except Exception:
                    pass
            row_sums = p.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            p = p / row_sums
            cls = np.array([str(x) for x in cls], dtype=object)
            pred_classes = np.argmax(p, axis=1)
            dist = Counter(cls[pred_classes])
            if 'benign' in dist and dist['benign'] / n_samples < 0.5:
                logger.warning("Model predicts 'benign' (majority) in only %.2f%% samples — imbalance detected", (dist['benign'] / n_samples * 100) if 'benign' in dist else 0)
            if 'webddos' in dist and dist['webddos'] == n_samples:
                logger.warning("Model predicts only 'webddos' (not majority) for all %d samples", n_samples)
            return p, cls
        except Exception:
            logger.exception("Model predict/proba failed for model %s", getattr(model, "__class__", type(model)))
            try:
                n_samples = int(np.asarray(X).shape[0])
            except Exception:
                n_samples = 0
            return np.zeros((n_samples, 1), dtype=float), np.array(['0'], dtype=object)

    def _hash_input(self, X, feature_names: Optional[List[str]]):
        try:
            X_np = np.asarray(X)
            flat = None
            try:
                flat = X_np.flatten().astype(float).tolist()
            except Exception:
                flat = X_np.flatten().tolist()
            key_bytes = pickle.dumps((tuple(X_np.shape), tuple(flat), tuple(feature_names or [])))
            return hashlib.sha1(key_bytes).hexdigest()
        except Exception:
            return None

    def _predict_proba_model_wrapper(self, model, X_full: np.ndarray, model_name: str):
        logger = logging.getLogger("combined_fixed_models")
        # safe copy & ensure 2D
        # сразу распаковать потенциальный контейнер
        try:
            model = _unwrap_model(model)
        except Exception:
            pass
        X = np.asarray(X_full, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        # choose scaler: prefer per-model, else ensemble.global scaler (self.scaler)
        model_scaler = getattr(model, "_per_model_scaler", None) or getattr(model, "_scaler", None)
        global_scaler = getattr(self, "scaler", None)
        use_scaler = None
        if model_scaler is not None:
            use_scaler = model_scaler
            logger.debug("Using per-model scaler for %s", model_name)
        elif global_scaler is not None:
            use_scaler = global_scaler
            logger.debug("Using ensemble/global scaler for %s", model_name)

        # apply scaler if present but do it safely (slice/pad X to scaler.n_features_in_ before transform)
        if use_scaler is not None:
            mean_attr = getattr(use_scaler, "mean_", None)
            if mean_attr is None:
                mean_attr = getattr(use_scaler, "mean", None)
            n_expected_scaler = getattr(use_scaler, "n_features_in_", None) or (
                len(mean_attr) if mean_attr is not None else None)
            try:
                if n_expected_scaler is not None and X.shape[1] != int(n_expected_scaler):
                    cur = X.shape[1]
                    exp = int(n_expected_scaler)
                    if cur > exp:
                        Xm = X[:, :exp]
                        logger.warning("Scaler: slicing input %d -> %d for model %s", cur, exp, model_name)
                    else:
                        pad = np.zeros((X.shape[0], exp - cur), dtype=float)
                        Xm = np.hstack([X, pad])
                        logger.warning("Scaler: padding input %d -> %d for model %s", cur, exp, model_name)
                else:
                    Xm = X
                X = use_scaler.transform(Xm)
            except Exception as e:
                logger.exception("Scaler transform failed for model %s: %s", model_name, e)
                # fallback: continue with unscaled X (but log)
                X = X_full if isinstance(X_full, np.ndarray) else np.asarray(X_full)

        # handle feature-name mapping (if model exposes them)
        fn_model = getattr(model, "feature_names_in_", None)
        if fn_model is None:
            fn_model = getattr(model, "feature_names", None)

        # Нормализуем возможный numpy.ndarray -> list
        if isinstance(fn_model, (np.ndarray, tuple)):
            try:
                fn_model = list(fn_model)
            except Exception:
                fn_model = None

        if fn_model is not None:
            idxs = []
            missing = []
            feat_names_all = getattr(self, "feat_names_all", []) or []
            for fn in fn_model:
                if fn in feat_names_all:
                    idxs.append(feat_names_all.index(fn))
                else:
                    # support Column_# pattern
                    if isinstance(fn, str) and fn.startswith("Column_"):
                        try:
                            ii = int(fn.split("_", 1)[1])
                            if 0 <= ii < X.shape[1]:
                                idxs.append(ii)
                                continue
                        except Exception:
                            pass
                    missing.append(fn)
            expected_n = getattr(model, "n_features_in_", None) or len(fn_model)
            if len(idxs) != expected_n:
                # fallback to positional mapping
                logger.warning("Model %s: mapped %d/%d feature names -> using positional mapping", model_name,
                               len(idxs), expected_n)
                if X.shape[1] >= expected_n:
                    idxs = list(range(expected_n))
                else:
                    idxs = list(range(X.shape[1]))
            X_model = X[:, idxs]
        else:
            # no feature names -> rely on model.n_features_in_ or use X
            expected_n = getattr(model, "n_features_in_", None)
            if expected_n is None:
                X_model = X
            else:
                if X.shape[1] == expected_n:
                    X_model = X
                elif X.shape[1] > expected_n:
                    logger.warning("Model %s expects %d features but input has %d -> slicing first %d columns",
                                   model_name, expected_n, X.shape[1], expected_n)
                    X_model = X[:, :expected_n]
                else:
                    pad = np.zeros((X.shape[0], expected_n - X.shape[1]), dtype=X.dtype)
                    X_model = np.hstack([X, pad])
                    logger.warning("Model %s expects %d features but input has %d -> padding with zeros", model_name,
                                   expected_n, X.shape[1])

        # final predict_proba
        try:
            p = model.predict_proba(X_model)
            p = np.asarray(p, dtype=float)
        except Exception as e:
            logger.exception("Model %s predict_proba failed after alignment: expected_n=%s provided=%d error=%s",
                             model_name, getattr(model, "n_features_in_", None), X_model.shape[1], e)
            raise

        classes = getattr(model, "classes_", None)
        if classes is None:
            classes = [str(i) for i in range(p.shape[1])]
        else:
            classes = list(classes)
        logger.info("Model %s: predict_proba returned shape=%s, used_input_cols=%d (expected ~%s)", model_name,
                    getattr(p, "shape", None), X_model.shape[1], getattr(model, "n_features_in_", None))
        return p, classes

    def predict_proba(self, X, global_feature_names: Optional[List[str]] = None) -> np.ndarray:
        logger = logging.getLogger("combined_fixed_models")
        key = self._hash_input(X, global_feature_names)
        if key is not None and getattr(self, "_cached_pred_key", None) == key and self._cached_pred is not None:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("predict_proba: returning cached result for identical input")
            return self._cached_pred.copy()

        X_np = np.asarray(X)
        if X_np.ndim == 1:
            X_np = X_np.reshape(1, -1)

        per_model = []
        global_labels_order = []

        logger.debug("Beginning per-model predict_proba aggregation: models=%s", list(self.models.keys()))

        for name, model_obj in list(self.models.items()):
            try:
                p, cls = self._predict_proba_model_wrapper(model_obj, X_np, name)
                if p is None:
                    logger.debug("Model %s returned None proba -> skip", name)
                    continue
                cls_list = [str(c) for c in (list(cls) if not isinstance(cls, str) else [cls])]
                unified = []
                for c in cls_list:
                    try:
                        mapped_list = self._process_model_labels(name, [c])
                        mapped = mapped_list[0] if mapped_list else None
                    except Exception:
                        mapped = None
                    if mapped is None:
                        mapped = self._normalize_label_str(c) or str(c).strip().lower()
                        if mapped is not None and mapped.isdigit():
                            mapped = self.numeric_to_name.get(mapped, mapped)
                    if mapped is None or mapped == "string":
                        logger.debug("Model %s: label %r normalized to None/skip", name, c)
                        continue
                    unified.append(mapped)

                if len(unified) < p.shape[1]:
                    for i in range(len(unified), p.shape[1]):
                        unified.append(str(i))
                elif len(unified) > p.shape[1]:
                    unified = unified[:p.shape[1]]

                sample_vals = (p[0].tolist() if p.size > 0 else [])
                logger.info("Model %s: proba shape=%s weight=%s unified_labels=%s sample_proba_row=%s",
                            name, p.shape, float(self.weights.get(name, 0.0)), unified, sample_vals)

                per_model.append((name, p, unified))
                for lab in unified:
                    if lab not in global_labels_order:
                        global_labels_order.append(lab)

            except Exception as e:
                logger.exception("Failed to get proba for model %s: %s", name, e)
                continue

        if not per_model:
            logger.warning("No per_model predictions available; returning empty probability matrix")
            self._cached_pred_key = None
            self._cached_pred = np.zeros((0, 0))
            return np.zeros((0, 0))

        def _sort_key(x):
            try:
                return (0, int(x))
            except Exception:
                return (1, x)

        try:
            sorted_global = sorted(global_labels_order, key=_sort_key)
        except Exception:
            sorted_global = sorted(global_labels_order)

        global_labels = np.array(sorted_global, dtype=object)
        self._global_classes = list(global_labels)
        logger.info("Aggregated global_labels (pre-check) = %s", self._global_classes)

        n_samples = per_model[0][1].shape[0]
        aggregated = np.zeros((n_samples, len(global_labels)), dtype=float)

        for name, p, unified in per_model:
            if p.size == 0:
                continue
            aligned = np.zeros((n_samples, len(global_labels)), dtype=float)
            ncols = p.shape[1]
            for col in range(ncols):
                label = unified[col] if col < len(unified) else str(col)
                if label is None or label == "string":
                    continue
                try:
                    gi = int(np.where(global_labels == label)[0][0])
                    aligned[:, gi] += p[:, col]
                except Exception:
                    logger.debug("predict_proba: model %s produced label %s not in global_labels -> skip", name, label)
                    continue
            w = float(self.weights.get(name, 0.0))
            aggregated += w * aligned

        if len(self._global_classes) == 1:
            only = self._global_classes[0]
            logger.error("Ensemble global classes reduced to single class: %s. Applying safe fallback.", only)
            if 'benign' not in self._global_classes:
                aggregated = np.hstack([aggregated, np.zeros((n_samples, 1), dtype=float)])
                self._global_classes.append('benign')
                global_labels = np.array(self._global_classes, dtype=object)

        row_sums = aggregated.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        aggregated = aggregated / row_sums

        logger.info("Aggregated probability matrix shape=%s global_classes=%s", aggregated.shape, self._global_classes)

        self._cached_pred_key = key
        self._cached_pred = aggregated
        return aggregated

    def predict(self, X, global_feature_names: Optional[List[str]] = None) -> np.ndarray:
        p = self.predict_proba(X, global_feature_names)
        if p.size == 0:
            return np.array([], dtype=object)
        idx = np.argmax(p, axis=1)
        gl = getattr(self, "_global_classes", None)
        labels = np.array([gl[i] if (gl is not None and i < len(gl)) else str(i) for i in idx], dtype=object)
        if self.global_label_names:
            labels = np.array([self.global_label_names.get(str(lab), str(lab)) for lab in labels], dtype=object)
        return labels

    def simulate_ensemble_with_weights(self, X, weights: Dict[str, float],
                                       global_feature_names: Optional[List[str]] = None):
        try:
            per_model = []
            global_labels_list: List[str] = []
            X_np = np.asarray(X)
            for name, model in self.models.items():
                if name == "river_model" and not self.use_river_model:
                    continue
                try:
                    p, cls = self._predict_proba_model(model, X_np, global_feature_names)
                    p = np.asarray(p)
                    if p.size == 0:
                        continue
                    mapping = self.label_mappings.get(name, {})
                    cls_list = [str(c) for c in (list(cls) if not isinstance(cls, str) else [cls])]
                    mapped_cls = []
                    for c in cls_list:
                        cn = self._normalize_label_str(c) or c.strip().lower()
                        mapped = mapping.get(cn, mapping.get(c.strip().lower(), cn))
                        if mapped is not None and mapped != "string":
                            if isinstance(mapped, str) and mapped.isdigit():
                                mapped = self.numeric_to_name.get(mapped, mapped)
                            mapped_cls.append(mapped)
                    for lab in mapped_cls:
                        if lab is not None and lab not in global_labels_list and lab != "string":
                            global_labels_list.append(lab)
                    per_model.append((name, p, mapped_cls))
                except Exception:
                    logger.exception("simulate: failed to get proba for model %s", name)
                    continue
            if not per_model:
                return None, None, None
            global_labels = np.array(sorted(global_labels_list, key=lambda x: int(x) if x.isdigit() else 999),
                                     dtype=object)
            n_samples = per_model[0][1].shape[0]
            aggregated = np.zeros((n_samples, len(global_labels)), dtype=float)
            for name, p, mapped_cls in per_model:
                ncols = p.shape[1] if p.ndim == 2 else 1
                aligned = np.zeros((n_samples, len(global_labels)), dtype=float)
                for col_idx in range(ncols):
                    target_label = mapped_cls[col_idx] if col_idx < len(mapped_cls) else str(col_idx)
                    if target_label is None or target_label == "string":
                        continue
                    try:
                        gi = int(np.where(global_labels == target_label)[0][0])
                        aligned[:, gi] += p[:, col_idx]
                    except Exception:
                        logger.debug("simulate: target_label %s not in global_labels", target_label)
                        continue
                w = float(weights.get(name, 0.0))
                aggregated += w * aligned
            row_sums = aggregated.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            aggregated = aggregated / row_sums
            pred_idx = np.argmax(aggregated, axis=1)
            pred_labels = np.array([global_labels[i] for i in pred_idx], dtype=object)
            dist = Counter(pred_labels)
            if 'webddos' in dist and dist['webddos'] > dist.get('benign', 0):
                logger.warning("Simulated ensemble biased to 'webddos' (count=%d) over 'benign' (count=%d) — not matching majority", dist['webddos'], dist.get('benign', 0))
            return pred_labels, aggregated, list(global_labels)
        except Exception:
            logger.exception("simulate_ensemble_with_weights failed")
            return None, None, None

    def evaluate_models(self, X_val, y_val, global_feature_names: Optional[List[str]] = None) -> Dict[
        str, Dict[str, Optional[float]]]:
        res: Dict[str, Dict[str, Optional[float]]] = {}
        try:
            X_np = np.asarray(X_val)
        except Exception:
            X_np = X_val
        try:
            ens_preds = self.predict(X_np, global_feature_names)
            if ens_preds is None or len(ens_preds) == 0:
                res['__ensemble__'] = {'f1': None, 'precision': None, 'recall': None, 'accuracy': None}
            else:
                logger.info("Raw y_val in evaluate_models: %s (first 10)", list(y_val[:10]))  # ADDED: Log raw y_val
                y_norm = [self._normalize_label(y) for y in y_val]
                p_norm = [self._normalize_label(p) for p in ens_preds]
                y_s = np.array(y_norm, dtype=object)
                p_s = np.array(p_norm, dtype=object)
                from collections import Counter
                logger.info("Ensemble y_s dist: %s", dict(Counter(y_s)))
                logger.info("Ensemble p_s dist: %s", dict(Counter(p_s)))
                logger.info("Ensemble examples: %s", [(y_norm[i], p_norm[i]) for i in range(min(5, len(y_norm)))])
                y_majority = max(Counter(y_s), key=Counter(y_s).get)
                p_majority = max(Counter(p_s), key=Counter(p_s).get)
                if y_majority == 'benign' and p_majority == 'webddos':
                    logger.warning("Ensemble mismatch: y majority 'benign' (%d), p majority 'webddos' (%d) — bias problem", Counter(y_s)['benign'], Counter(p_s)['webddos'])
                try:
                    res['__ensemble__'] = {
                        'f1': float(f1_score(y_s, p_s, average='macro', zero_division=0)),
                        'precision': float(precision_score(y_s, p_s, average='macro', zero_division=0)),
                        'recall': float(recall_score(y_s, p_s, average='macro', zero_division=0)),
                        'accuracy': float(accuracy_score(y_s, p_s))
                    }
                    if '__ensemble__' in res and res['__ensemble__']['accuracy'] is not None:
                        self.last_accuracy = res['__ensemble__']['accuracy']
                except ValueError as ve:
                    if "Only one class present" in str(ve) or "zero_division" in str(ve):
                        res['__ensemble__'] = {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 0.0}
                    else:
                        raise
        except Exception:
            logger.exception("Ensemble evaluation failed")
            res['__ensemble__'] = {'f1': None, 'precision': None, 'recall': None, 'accuracy': None}
        for name, model in self.models.items():
            if name == "river_model" and not self.use_river_model:
                continue
            try:
                target_n = get_expected_n_features_for_model(model)
                try:
                    X_for_model = X_np if target_n is None else pad_or_truncate_X_numpy(np.asarray(X_np), target_n)
                except Exception:
                    X_for_model = X_np
                preds = None
                is_online_like = hasattr(model, "learn") and hasattr(model, "predict") and not hasattr(model,
                                                                                                       "predict_proba")
                X_arr = np.asarray(X_for_model)
                if X_arr.ndim == 1:
                    X_arr = X_arr.reshape(1, -1)
                if X_arr.ndim == 2 and X_arr.shape[1] == 0:
                    logger.debug(
                        "evaluate_models: model %s would be called with 0 features -> using _predict_proba_model fallback",
                        name)
                    proba, cls = self._predict_proba_model(model, X_arr, global_feature_names)
                    proba = np.asarray(proba)
                    if proba.size == 0:
                        preds = np.array([], dtype=object)
                    else:
                        idx = np.argmax(proba, axis=1)
                        preds = np.array([str(cls[i]) if i < len(cls) else str(i) for i in idx], dtype=object)
                else:
                    if is_online_like:
                        proba, cls = self._predict_proba_model(model, X_for_model, global_feature_names)
                        proba = np.asarray(proba)
                        if proba.size == 0:
                            preds = np.array([], dtype=object)
                        else:
                            idx = np.argmax(proba, axis=1)
                            preds = np.array([str(cls[i]) if i < len(cls) else str(i) for i in idx], dtype=object)
                    else:
                        if hasattr(model, "predict"):
                            try:
                                preds = model.predict(X_for_model)
                                preds = np.asarray(preds)
                                if preds.ndim > 1:
                                    preds = np.argmax(preds, axis=1)
                                if np.issubdtype(preds.dtype, np.integer) and hasattr(model, "classes_"):
                                    try:
                                        cls_arr = np.asarray([str(x) for x in model.classes_ if str(x) != "string"],
                                                             dtype=object)
                                        preds = np.array(
                                            [cls_arr[int(i)] if int(i) < len(cls_arr) else str(i) for i in preds],
                                            dtype=object)
                                    except Exception:
                                        preds = np.array([str(x) for x in preds if str(x) != "string"], dtype=object)
                                else:
                                    preds = np.array([str(x) for x in preds if str(x) != "string"], dtype=object)
                            except Exception as e:
                                logger.exception("Direct predict failed for model %s (falling back to proba): %s", name,
                                                 e)
                                proba, cls = self._predict_proba_model(model, X_for_model, global_feature_names)
                                proba = np.asarray(proba)
                                if proba.size == 0:
                                    preds = np.array([], dtype=object)
                                else:
                                    idx = np.argmax(proba, axis=1)
                                    preds = np.array([str(cls[i]) if i < len(cls) else str(i) for i in idx],
                                                     dtype=object)
                        else:
                            proba, cls = self._predict_proba_model(model, X_for_model, global_feature_names)
                            proba = np.asarray(proba)
                            if proba.size == 0:
                                preds = np.array([], dtype=object)
                            else:
                                idx = np.argmax(proba, axis=1)
                                preds = np.array([str(cls[i]) if i < len(cls) else str(i) for i in idx], dtype=object)
                preds_norm = []
                for pval in preds:
                    pn = self._normalize_label(pval)
                    if pn != "string":
                        preds_norm.append(pn)
                logger.info("Raw y_val in model %s eval: %s (first 10)", name, list(y_val[:10]))  # ADDED: Raw y_val per model
                y_norm = [self._normalize_label(y) for y in y_val]
                y_s = np.array(y_norm, dtype=object)
                p_s = np.array(preds_norm, dtype=object) if preds_norm else np.array([], dtype=object)
                from collections import Counter
                logger.info("Model %s y_s dist: %s", name, dict(Counter(y_s)))
                logger.info("Model %s p_s dist: %s", name, dict(Counter(p_s)))
                logger.info("Model %s examples: %s", name, [(y_norm[i], preds_norm[i]) for i in range(min(5, len(y_norm))) if i < len(preds_norm)])
                y_majority = max(Counter(y_s), key=Counter(y_s).get)
                p_majority = max(Counter(p_s), key=Counter(p_s).get) if len(p_s) > 0 else None
                if p_majority == 'webddos' and y_majority == 'benign':
                    logger.warning("Model %s biased: predicts 'webddos' as majority (%d/%d), but y majority 'benign' (%d)", name, Counter(p_s).get('webddos', 0), len(p_s), Counter(y_s).get('benign', 0))
                if p_s.size == 0:
                    res[name] = {'f1': None, 'precision': None, 'recall': None, 'accuracy': None}
                else:
                    try:
                        res[name] = {
                            'f1': float(f1_score(y_s, p_s, average='macro', zero_division=0)),
                            'precision': float(precision_score(y_s, p_s, average='macro', zero_division=0)),
                            'recall': float(recall_score(y_s, p_s, average='macro', zero_division=0)),
                            'accuracy': float(accuracy_score(y_s, p_s))
                        }
                    except ValueError as ve:
                        if "Only one class present" in str(ve) or "zero_division" in str(ve):
                            res[name] = {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 0.0}
                        else:
                            raise
            except Exception as e:
                logger.exception("Evaluation of model %s failed: %s", name, e)
                res[name] = {'f1': None, 'precision': None, 'recall': None, 'accuracy': None}
        return res

    def propose_weights_by_f1(self, metrics: Dict[str, Dict[str, Optional[float]]], base_min: float = 1e-6) -> Dict[
        str, float]:
        vals: Dict[str, float] = {}
        for name in self.models.keys():
            m = metrics.get(name)
            if m is None:
                vals[name] = base_min
            else:
                f = m.get('f1')
                if f is None or not (isinstance(f, float) or isinstance(f, int)):
                    vals[name] = base_min
                else:
                    vals[name] = max(float(f), base_min)
        total = sum(vals.values())
        if total == 0:
            n = len(vals)
            return {k: 1.0 / n for k in vals.keys()}
        if all(v == base_min for v in vals.values()):
            logger.warning("All model F1=0, proposing uniform weights — adaptation may fail due to bias")
        return {k: float(v) / total for k, v in vals.items()}

    def _snapshot(self) -> Dict[str, Any]:
        return {'ts': datetime.utcnow().isoformat(), 'weights': dict(self.weights)}

    def update_weights(self, new_weights: Dict[str, float], tag: Optional[str] = None, notes: Optional[str] = None):
        with self._lock:
            prev = self._snapshot()
            self._history.append(prev)
            s = float(sum(new_weights.values())) if sum(new_weights.values()) != 0 else 1.0
            self.weights = {k: float(new_weights.get(k, 0.0)) / s for k in self.models.keys()}
            logger.info("Applied new ensemble weights: %s", self.weights)
            try:
                ver_tag = tag or f"ensemble_weights_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
                cfg = {'weights': self.weights, 'notes': notes}
                if utils is not None and hasattr(utils, "log_model_version_sql"):
                    utils.log_model_version_sql(ver_tag, description="Ensemble weights update", config=cfg)
                logger.info("Logged ensemble weights to DB as %s", ver_tag)
            except Exception as e:
                logger.debug("Failed to log ensemble weights to DB: %s", e)

    def rollback(self) -> bool:
        with self._lock:
            if not self._history:
                logger.warning("Rollback requested but history empty")
                return False
            last = self._history.pop()
            self.weights = dict(last['weights'])
            logger.info("Rollback applied, restored weights to: %s", self.weights)
            try:
                ver_tag = f"ensemble_weights_rollback_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
                cfg = {'weights': self.weights, 'notes': f'rollback to snapshot {last.get("ts")}'}
                if utils is not None and hasattr(utils, "log_model_version_sql"):
                    utils.log_model_version_sql(ver_tag, description="Ensemble rollback", config=cfg)
                logger.info("Logged ensemble rollback to DB as %s", ver_tag)
            except Exception as e:
                logger.debug("Failed to log rollback to DB: %s", e)
            return True

    def apply_adaptation(self, X_val, y_val, min_improve: float = 1e-3,
                         global_feature_names: Optional[List[str]] = None) -> Tuple[bool, Dict[str, Any]]:
        details: Dict[str, Any] = {}
        try:
            try:
                X_np = np.asarray(X_val)
            except Exception:
                X_np = X_val
            valid_idx = [i for i, y in enumerate(y_val) if self._normalize_label(y) != "unknown"]
            logger.info("Valid samples count: %d out of %d", len(valid_idx), len(y_val))
            if len(valid_idx) < 10:
                details['reason'] = 'too_few_valid_samples'
                logger.warning("apply_adaptation: too few valid samples (%d < 10); skipping adaptation", len(valid_idx))
                return False, details
            X_val_valid = X_np[valid_idx] if hasattr(X_np, '__getitem__') else [X_val[i] for i in valid_idx]
            y_val_valid = [y_val[i] for i in valid_idx]
            from collections import Counter
            y_dist = dict(Counter([self._normalize_label(y) for y in y_val_valid]))
            logger.info("Valid y dist: %s", y_dist)
            majority_class = max(y_dist, key=y_dist.get)
            if majority_class != 'benign':
                logger.warning("Validation y majority is '%s' (%d), not 'benign' — unexpected imbalance", majority_class, y_dist[majority_class])
            metrics = self.evaluate_models(X_val_valid, y_val_valid, global_feature_names)
            details['per_model_metrics'] = metrics
            current_f1 = metrics.get('__ensemble__', {}).get('f1')
            details['current_f1'] = current_f1
            try:
                y_arr = np.array([self._normalize_label(y) for y in y_val_valid])
                if len(np.unique(y_arr)) < 2:
                    details['reason'] = 'validation_single_class_or_too_small'
                    logger.warning("apply_adaptation: validation has <2 unique classes; skipping adaptation")
                    return False, details
            except Exception:
                pass
            proposed_weights = self.propose_weights_by_f1(metrics)
            details['proposed_weights'] = proposed_weights
            logger.info("apply_adaptation: current_f1=%s proposed_weights=%s", current_f1, proposed_weights)
            sim_preds, sim_proba, sim_labels = self.simulate_ensemble_with_weights(X_val_valid, proposed_weights,
                                                                                   global_feature_names)
            details['simulated_preds_dist'] = (
                pd.Series(sim_preds).value_counts().to_dict() if sim_preds is not None else None)
            new_f1 = None
            if sim_preds is not None and len(sim_preds) > 0:
                try:
                    y_s = np.array([self._normalize_label(y) for y in y_val_valid])
                    p_s = np.array([self._normalize_label(p) for p in sim_preds])
                    from collections import Counter
                    logger.info("Simulated p_s dist: %s", dict(Counter(p_s)))
                    new_f1 = float(f1_score(y_s, p_s, average='macro', zero_division=0))
                except Exception:
                    logger.exception("Failed compute new_f1 from simulated preds")
                    new_f1 = None
            details['new_f1'] = new_f1
            if (new_f1 is None) or (current_f1 is None):
                logger.info("Adaptation cannot decide (None metrics) -> abort (no changes applied)")
                return False, details
            improvement = new_f1 - current_f1
            details['improvement'] = improvement
            if improvement >= float(min_improve):
                self.update_weights(proposed_weights, tag=None,
                                    notes=f"proposed by F1 adaptation; triggered at {datetime.utcnow().isoformat()}")
                logger.info("Adaptation accepted: f1 improved from %.6f to %.6f (Δ=%.6f)", current_f1, new_f1,
                            improvement)
                new_metrics = self.evaluate_models(X_val_valid, y_val_valid, global_feature_names)
                self.last_accuracy = new_metrics['__ensemble__']['accuracy']
                try:
                    ver_tag = f"ensemble_adapt_accept_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
                    if utils is not None and hasattr(utils, "log_model_version_sql"):
                        utils.log_model_version_sql(ver_tag, description="Ensemble adaptation accepted",
                                                    config={'prev_f1': current_f1, 'new_f1': new_f1,
                                                            'weights': self.weights})
                except Exception:
                    logger.debug("Failed to log acceptance")
                return True, details
            else:
                logger.info("Adaptation rejected (simulated): improvement %.6f < min_improve %.6f -> no changes",
                            improvement, float(min_improve))
                if current_f1 == 0 and new_f1 == 0:
                    logger.warning("Adaptation rejected with F1=0 — likely all models biased to 'webddos', check training data")
                return False, details
        except Exception as e:
            logger.exception("apply_adaptation failed: %s", e)
            return False, details

    def staged_promote(self, version: str, canary_percent: float = 5.0, canary_windows: int = 500) -> bool:
        with self._lock:
            try:
                if canary_percent <= 0 or canary_percent > 100:
                    raise ValueError("canary_percent must be in (0,100]")
                prev = getattr(self, "_active_version", None)
                self._previous_version = prev
                self._canary_info = {
                    "version": version,
                    "percent": float(canary_percent),
                    "windows_left": int(canary_windows),
                    "start_ts": datetime.utcnow().isoformat(),
                    "metrics": []
                }
                try:
                    if utils is not None and hasattr(utils, "log_model_version_sql"):
                        utils.log_model_version_sql(version, description="Promote to CANARY",
                                                    config={"canary_percent": canary_percent,
                                                            "canary_windows": canary_windows,
                                                            "previous_version": self._previous_version})
                except Exception:
                    logger.debug("staged_promote: models.utils not available or failed to log")
                logger.info("staged_promote: version=%s set as canary (percent=%s windows=%s)",
                            version, canary_percent, canary_windows)
                return True
            except Exception as e:
                logger.exception("staged_promote failed for %s: %s", version, e)
                return False

    def finalize_promote(self, version: str) -> bool:
        with self._lock:
            try:
                prev = getattr(self, "_active_version", None)
                self._previous_version = prev
                self._active_version = version
                if self._canary_info and self._canary_info.get("version") == version:
                    self._canary_info = None
                try:
                    if utils is not None and hasattr(utils, "log_model_version_sql"):
                        utils.log_model_version_sql(version, description="Finalize promote -> ACTIVE",
                                                    config={"previous_version": self._previous_version})
                except Exception:
                    logger.debug("finalize_promote: logging to DB failed or models.utils missing")
                logger.info("finalize_promote: promoted %s to active (previous=%s)", version, self._previous_version)
                return True
            except Exception as e:
                logger.exception("finalize_promote failed for %s: %s", version, e)
                return False

    def rollback_to(self, version: Optional[str] = None) -> bool:
        with self._lock:
            try:
                target = version or getattr(self, "_previous_version", None)
                if not target:
                    logger.warning("rollback_to: no target version specified and no previous_version known")
                    return False
                old_active = getattr(self, "_active_version", None)
                self._active_version = target
                self._canary_info = None
                if self._history:
                    try:
                        last_snap = self._history.pop()
                        self.weights = dict(last_snap['weights'])
                        logger.info("rollback_to: restored ensemble weights from last snapshot")
                    except Exception:
                        logger.exception("rollback_to: failed to restore weights from history; continuing")
                try:
                    if utils is not None and hasattr(utils, "log_model_version_sql"):
                        utils.log_model_version_sql(target,
                                                    description=f"Rollback performed. reverted from {old_active}",
                                                    config={"reverted_from": old_active, "reverted_to": target})
                except Exception:
                    logger.debug("rollback_to: logging to DB failed or models.utils missing")
                logger.info("rollback_to: active version set to %s (was %s)", target, old_active)
                return True
            except Exception as e:
                logger.exception("rollback_to failed: %s", e)
                return False

    def auto_rollback_check(self,
                            metrics_fetcher: Optional[Callable[[str, int], Dict[str, float]]] = None,
                            degrade_threshold: float = -0.05,
                            min_windows: int = 100) -> Tuple[bool, Dict[str, Any]]:
        details = {}
        with self._lock:
            try:
                if not self._canary_info and not self._active_version:
                    details['reason'] = 'no_canary_or_active'
                    return False, details
                canary = self._canary_info
                if canary is None:
                    details['reason'] = 'no_canary'
                    return False, details
                version = canary.get('version')
                fetcher = metrics_fetcher
                if fetcher is None:
                    try:
                        fetcher = lambda v, windows: utils.get_recent_metrics(v, windows)
                    except Exception:
                        fetcher = None
                if fetcher is None:
                    details['reason'] = 'no_metrics_fetcher'
                    logger.debug("auto_rollback_check: no metrics_fetcher available")
                    return False, details
                cand_metrics = fetcher(version, min_windows)
                prev_version = self._previous_version
                base_metrics = fetcher(prev_version, min_windows) if prev_version else None
                details['candidate'] = cand_metrics
                details['previous'] = base_metrics
                if not cand_metrics or 'f1' not in cand_metrics:
                    details['reason'] = 'insufficient_candidate_metrics'
                    return False, details
                if not base_metrics or 'f1' not in base_metrics:
                    details['reason'] = 'insufficient_baseline_metrics'
                    return False, details
                delta = (cand_metrics['f1'] - base_metrics['f1']) / max(1e-9, base_metrics['f1'])
                details['f1_delta'] = delta
                if delta < degrade_threshold:
                    ok = self.rollback_to(prev_version)
                    details['rolled_back'] = ok
                    details['reason'] = f"f1_delta {delta:.4f} < threshold {degrade_threshold:.4f}"
                    logger.warning("auto_rollback_check: rolling back from %s to %s due to delta %.4f",
                                   version, prev_version, delta)
                    return ok, details
                details['decision'] = 'keep_candidate'
                return False, details
            except Exception as e:
                logger.exception("auto_rollback_check failed: %s", e)
                details['exception'] = str(e)
                return False, details

    def get_weights(self) -> Dict[str, float]:
        with self._lock:
            return dict(self.weights)

    def get_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def add_or_replace_model(self, name: str, model_obj: Any, initial_weight: Optional[float] = None):
        with self._lock:
            self.models[name] = model_obj
            if initial_weight is None:
                initial_weight = 1.0 / max(1, len(self.models))
            new_weights = {k: float(self.weights.get(k, 0.0)) for k in self.models.keys()}
            new_weights[name] = float(initial_weight)
            s = sum(new_weights.values()) or 1.0
            self.weights = {k: float(v) / s for k, v in new_weights.items()}
            logger.info("add_or_replace_model: models=%s weights=%s", list(self.models.keys()), self.weights)

    def load_candidate_version_and_replace(self, version: str, target_model_name: str = "lgb_candidate"):
        try:
            sql = "SELECT TOP(1) ArtifactPath FROM ModelRegistry WHERE Version = ?"
            rows = None
            try:
                from db_client import read_query
                rows = read_query(sql, (version,))
            except Exception:
                rows = None
            if not rows:
                logger.error("No ArtifactPath found in ModelRegistry for version %s", version)
                return False
            artifact = rows[0][0] if isinstance(rows[0], (list, tuple)) else (
                rows[0].get("ArtifactPath") if isinstance(rows[0], dict) else None)
            if not artifact:
                logger.error("Empty ArtifactPath for version %s", version)
                return False
            base = os.path.splitext(artifact)[0]
            meta_candidates = [f"{base}_meta.pkl", os.path.join(os.path.dirname(artifact), f"{version}_meta.pkl")]
            meta_path = None
            for m in meta_candidates:
                if m and os.path.exists(m):
                    meta_path = m
                    break
            try:
                model_obj, meta = _load_lgb_and_meta(artifact, meta_path)
            except Exception:
                model_obj, meta = None, None
            if model_obj is None:
                logger.error("Failed load model artifact %s", artifact)
                return False
            self.add_or_replace_model(target_model_name, model_obj, initial_weight=0.01)
            with self._lock:
                self._active_version = version
            logger.info("Loaded candidate version %s into ensemble as %s", version, target_model_name)
            try:
                if utils is not None and hasattr(utils, "log_model_version_sql"):
                    utils.log_model_version_sql(version, description="Loaded into EnsembleManager",
                                                config={"target_name": target_model_name})
            except Exception:
                logger.debug("utils logging suppressed/failed")
            return True
        except Exception as e:
            logger.exception("load_candidate_version_and_replace failed for %s: %s", version, e)
            return False

    @staticmethod
    def load_models_from_dir(models_dir: str) -> Dict[str, Any]:
        """
        Load model artifacts from directory.

        Returns a dict with two top-level keys:
          - "models": Dict[name, model_obj]  (only actual model-like objects)
          - "meta":   Dict of metadata keys (e.g. _weights_initial, _label_encoder, _global_scaler)
        This avoids mixing metadata items into the model dict (which previously caused
        metadata to be treated as models by EnsembleManager).
        """
        logger = logging.getLogger("combined_fixed_models")
        models_found: Dict[str, Any] = {}
        meta: Dict[str, Any] = {}

        if not models_dir:
            models_dir = "/models"
        models_dir = os.path.abspath(models_dir)
        try:
            if not os.path.isdir(models_dir):
                logger.debug("models_dir %s is not a directory or doesn't exist", models_dir)
                return {"models": {}, "meta": {}}
        except Exception:
            return {"models": {}, "meta": {}}

        model_exts = {".pkl", ".joblib", ".keras", ".h5", ".pt"}
        blacklist_prefixes = {
            "label_encoder", "scaler", "feature_names", "features", "train_test_split",
            "top_feature_idxs", "labels", "labels_encoded", "calib", "models_metadata_index",
            "config", "oof_proba", "oof_stack", "processed_wfids", "models.py", "utils.py"
        }

        files = [os.path.join(models_dir, f) for f in os.listdir(models_dir)]
        candidates = []
        for path in files:
            if os.path.isdir(path):
                continue
            base = os.path.basename(path)
            name, ext = os.path.splitext(base)
            if ext.lower() in model_exts:
                if name.lower() in blacklist_prefixes:
                    logger.debug("Skipping blacklisted artifact %s", base)
                    continue
                candidates.append(path)

        def _try_load(path: str):
            base = os.path.basename(path)
            name, ext = os.path.splitext(base)
            try:
                if ext.lower() in (".keras", ".h5"):
                    try:
                        from tensorflow.keras.models import load_model as keras_load_model
                        m = keras_load_model(path, compile=False)
                        return name, m
                    except Exception as e:
                        logger.debug("keras load failed for %s: %s", path, e)
                        return None, None
                elif ext.lower() in (".pkl", ".joblib", ".pt"):
                    try:
                        with open(path, "rb") as f:
                            m = pickle.load(f)
                            return name, m
                    except Exception as e:
                        logger.debug("pickle load failed for %s: %s", path, e)
                        try:
                            import joblib
                            m = joblib.load(path)
                            return name, m
                        except Exception as e2:
                            logger.debug("joblib load failed for %s: %s", path, e2)
                            return None, None
                else:
                    return None, None
            except Exception:
                logger.debug("Unhandled exception when loading %s: %s", path, traceback.format_exc())
                return None, None

        loaded_models = {}
        loaded_meta_scores = {}
        # Load global scaler / label encoder if present (kept in meta, not in models)
        global_scaler = None
        global_scaler_path = os.path.join(models_dir, "scaler.pkl")
        if os.path.exists(global_scaler_path):
            try:
                global_scaler = safe_load_pickle(global_scaler_path)
                logger.info("Loaded global scaler from %s", global_scaler_path)
            except Exception:
                logger.warning("Failed to load global scaler %s", global_scaler_path)

        label_encoder = None
        le_path = os.path.join(models_dir, "label_encoder.pkl")
        if os.path.exists(le_path):
            try:
                label_encoder = safe_load_pickle(le_path)
                logger.info("Loaded label_encoder from %s", le_path)
            except Exception:
                logger.warning("Failed to load label_encoder %s", le_path)

        for path in sorted(candidates):
            name, model_obj = _try_load(path)
            if name is None or model_obj is None:
                logger.debug("Skipping file (not loadable as model): %s", path)
                continue

            # quick model-likeness check (you might already have _is_likely_model_obj)
            try:
                if not _is_likely_model_obj(model_obj):
                    logger.debug("Loaded object %s from %s seems NOT model-like; skipping", name, path)
                    continue
            except Exception:
                # fallback: accept usual sklearn/xgb/lgb models (if check fails)
                pass

            meta_path = os.path.join(models_dir, f"{name}.meta.json")
            md = {}
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as mf:
                        md = json.load(mf)
                    logger.info("Loaded meta for %s", name)
                except Exception:
                    logger.debug("Failed to read meta for %s: %s", name, traceback.format_exc())

            # attach feature_names if present
            if isinstance(md.get("feature_names"), list):
                try:
                    setattr(model_obj, "feature_names", [str(x) for x in md["feature_names"]])
                    logger.info("Attached feature_names to model %s: len=%d", name, len(model_obj.feature_names))
                except Exception:
                    logger.debug("Failed to attach feature_names to %s", name)

            # attach expected_n_features if present
            if "expected_n_features" in md:
                try:
                    model_obj.expected_n_features = int(md["expected_n_features"])
                    logger.info("Attached expected_n_features=%d to model %s", model_obj.expected_n_features, name)
                except Exception:
                    pass

            # Build per-model scaler:
            per_model_scaler = None
            try:
                meta_scaler = md.get("scaler")
                if isinstance(meta_scaler, dict) and "mean" in meta_scaler and "scale" in meta_scaler:
                    if isinstance(md.get("feature_names"), list) and len(meta_scaler["mean"]) == len(
                            md["feature_names"]):
                        per_model_scaler = ArrayScaler(meta_scaler["mean"], meta_scaler["scale"])
                        logger.info("Attached per-model scaler to %s from meta (len=%d)", name,
                                    per_model_scaler.n_features_in_)
                    else:
                        try:
                            per_model_scaler = ArrayScaler(meta_scaler["mean"], meta_scaler["scale"])
                            logger.warning(
                                "Attached per-model scaler to %s from meta (length mismatch vs feature_names)", name)
                        except Exception:
                            per_model_scaler = None
                # fallback: if meta.extra.kept_feature_indices and global scaler present -> slice global scaler
                if per_model_scaler is None and global_scaler is not None:
                    kept = md.get("extra", {}).get("kept_feature_indices")
                    if isinstance(kept, list) and kept:
                        gmean = getattr(global_scaler, "mean_", None) or getattr(global_scaler, "mean", None)
                        gscale = getattr(global_scaler, "scale_", None) or getattr(global_scaler, "scale", None)
                        if gmean is not None and gscale is not None:
                            try:
                                idxs = [int(i) for i in kept]
                                mm = [gmean[i] for i in idxs]
                                ss = [gscale[i] for i in idxs]
                                per_model_scaler = ArrayScaler(mm, ss)
                                logger.info("Created per-model scaler for %s by slicing global scaler (len=%d)", name,
                                            per_model_scaler.n_features_in_)
                            except Exception:
                                logger.debug("Failed to slice global scaler for %s", name)
            except Exception:
                logger.debug("Error building per-model scaler for %s: %s", name, traceback.format_exc())

            if per_model_scaler is not None:
                try:
                    setattr(model_obj, "_per_model_scaler", per_model_scaler)
                except Exception:
                    pass

            # attach label mapping if provided in meta
            mapping_found = None
            try:
                if isinstance(md.get("label_mapping"), dict):
                    mapping_found = md.get("label_mapping")
                else:
                    classes = md.get("classes") or md.get("class_names") or None
                    le_classes = md.get("le_classes") or md.get("label_encoder_classes") or None
                    if isinstance(classes, list) and isinstance(le_classes, list) and len(classes) == len(le_classes):
                        mapping_found = {str(classes[i]): str(le_classes[i]) for i in range(len(classes))}
                if mapping_found:
                    norm_map = {}
                    for k, v in mapping_found.items():
                        kn = EnsembleManager._normalize_label_str(k) or str(k).strip().lower()
                        vn = EnsembleManager._normalize_label_str(v) or str(v).strip().lower()
                        if vn != "string":
                            norm_map[kn] = vn
                    if norm_map:
                        setattr(model_obj, "_label_mapping", norm_map)
                        logger.info("Attached label_mapping to model %s from meta", name)
            except Exception:
                logger.debug("Failed to attach label_mapping for %s", name)

            loaded_models[name] = model_obj

            # extract meta performance score for weighting if available
            for key in ("f1", "val_f1", "validation_f1", "auc_pr", "auc_roc", "precision"):
                try:
                    val = md.get(key)
                    if val is not None:
                        loaded_meta_scores[name] = max(0.0, float(val))
                        break
                except Exception:
                    continue

        if not loaded_models:
            logger.info("No model artifacts found in %s", models_dir)
            return {"models": {}, "meta": {}}

        # compute initial weights
        if loaded_meta_scores:
            scores = {n: loaded_meta_scores.get(n, 0.0) for n in loaded_models.keys()}
            total = sum(scores.values())
            if total <= 0:
                nmods = len(loaded_models)
                weights = {nme: 1.0 / nmods for nme in loaded_models.keys()}
            else:
                weights = {nme: float(scores.get(nme, 0.0)) / total for nme in loaded_models.keys()}
        else:
            nmods = len(loaded_models)
            weights = {nme: 1.0 / nmods for nme in loaded_models.keys()}

        logger.info("load_models_from_dir: loaded %d models from %s: %s", len(loaded_models), models_dir,
                    list(loaded_models.keys()))
        logger.info("load_models_from_dir: initial weights: %s", weights)

        # unwrap models
        models_unwrapped = {}
        for k, m in loaded_models.items():
            try:
                um = _unwrap_model(m)
                models_unwrapped[k] = um
            except Exception:
                models_unwrapped[k] = m

        # attach metadata to separate dict (do NOT mix into models_unwrapped)
        meta["_weights_initial"] = weights
        if label_encoder is not None:
            meta["_label_encoder"] = label_encoder
        if global_scaler is not None:
            meta["_global_scaler"] = global_scaler

        return {"models": models_unwrapped, "meta": meta}

# If this file is run directly, demonstrate minimal usage
if __name__ == "__main__":
    # demo: create dummy sklearn-like models using simple functions
    class DummyModel:
        def __init__(self, label):
            self.label = label
            self.classes_ = np.array(['BENIGN', 'DDoS'], dtype=object)
            self.n_features_in_ = 4
        def predict_proba(self, X):
            X = np.asarray(X)
            n = X.shape[0]
            # fake proba based on sum of features
            s = X.sum(axis=1)
            p_attack = np.clip((s - 1.0) / 4.0, 0, 1)
            return np.vstack([1 - p_attack, p_attack]).T

    m1 = DummyModel('m1')
    m2 = DummyModel('m2')
    em = EnsembleManager({'m1': m1, 'm2': m2})
    X = np.array([[0,0,0,0],[1,1,1,1],[2,2,2,2]])
    print("Proba:", em.predict_proba(X))
    print("Pred:", em.predict(X))
    # propose weights from fake metrics
    fake_metrics = {'m1': {'f1': 0.6}, 'm2': {'f1': 0.9}}
    print("Proposed:", em.propose_weights_by_f1(fake_metrics))
    # apply adaptation with synthetic y
    y = np.array(['BENIGN','DDoS','DDoS'])
    ok, details = em.apply_adaptation(X, y, min_improve=0.0001)
    print("Adaptation result:", ok, details)
