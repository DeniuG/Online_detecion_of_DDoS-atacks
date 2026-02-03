from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, Iterable
import numpy as np
import pandas as pd
import json
import os
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class InductiveConformalPredictor:
    def __init__(
        self,
        model: Any,
        classes: Optional[Sequence[str]] = None,
        nonconformity: Optional[str] = None,
        mondrian: bool = True,
        mondrian_key: Optional[str] = None,
        missing_class_strategy: str = "global",  # 'conservative' | 'global' | 'uniform'
        pooled_label: str = "__POOLED__",
    ):
        """
        :param model: sklearn-like model with predict_proba and classes_
        :param classes: optional explicit classes list
        :param nonconformity: '1-prob' (default) or 'logloss' or callable(prob_dict, y) -> float
        :param mondrian: whether to use per-class calibration (Mondrian)
        :param mondrian_key: optional, name of additional attribute used for further stratification; when set,
                             you must pass mondrian_vals arrays to fit/append/predict
        :param missing_class_strategy: behavior when calibration data for a class/bucket missing:
                                        'conservative' -> p=0.0
                                        'global' -> use pooled calibration
                                        'uniform' -> small uniform p ~ 1/(avg_n+1)
        """
        self.model = model
        self.classes_ = np.array(classes) if classes is not None else getattr(model, "classes_", None)
        if self.classes_ is None:
            raise ValueError("Model has no classes_ and no classes provided.")
        self.classes_ = np.array([str(c) for c in self.classes_])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self.mondrian = bool(mondrian)
        self.mondrian_key = mondrian_key
        if nonconformity is None or nonconformity == "1-prob":
            self.nonconformity_func = self._nc_1_minus_prob
        elif nonconformity == "logloss":
            self.nonconformity_func = self._nc_log_loss
        elif callable(nonconformity):
            self.nonconformity_func = nonconformity
        else:
            raise ValueError("Unknown nonconformity option")

        if missing_class_strategy not in ("conservative", "global", "uniform"):
            raise ValueError("missing_class_strategy must be one of 'conservative','global','uniform'")
        self.missing_class_strategy = missing_class_strategy
        self.pooled_label = pooled_label

        # calibration structure:
        # if mondrian_key is None:
        #   calib_scores: { class_name -> sorted numpy array }
        # else:
        #   calib_scores: { mondrian_val -> { class_name -> sorted numpy array } }
        self.calib_scores: Dict[str, Any] = {}
        # pooled scores per mondrian_val or global pooled
        self.pooled_scores: Dict[str, np.ndarray] = {}  # key -> pooled sorted arr

        # sliding window config (limit per class per mondrian bucket)
        self.max_calib_per_bucket: Optional[int] = None

    # ---------------------------
    # Nonconformity functions
    # ---------------------------
    @staticmethod
    def _nc_1_minus_prob(probs_dict: Dict[str, float], y_true: str) -> float:
        return 1.0 - float(probs_dict.get(y_true, 0.0))

    @staticmethod
    def _nc_log_loss(probs_dict: Dict[str, float], y_true: str) -> float:
        p = max(probs_dict.get(y_true, 1e-15), 1e-15)
        return -np.log(p)

    # ---------------------------
    # Calibration: fit / append
    # ---------------------------
    def fit(
        self,
        X_calib: Union[np.ndarray, pd.DataFrame],
        y_calib: Sequence[str],
        mondrian_vals: Optional[Sequence[str]] = None,
        overwrite: bool = True,
    ):
        """
        Fit calibration scores from a calibration set. If mondrian_vals provided and mondrian_key set,
        scores will be stored under each mondrian bucket.
        """
        probs = self._ensure_probs(self.model.predict_proba(X_calib))
        y_calib = np.array([str(y) for y in y_calib])
        n = probs.shape[0]
        if mondrian_vals is not None:
            mondrian_vals = np.array([str(v) for v in mondrian_vals])
            if mondrian_vals.shape[0] != n:
                raise ValueError("Length of mondrian_vals must match X_calib")
        else:
            mondrian_vals = np.array([self.pooled_label] * n)  # use pooled label if none

        tmp = defaultdict(lambda: defaultdict(list))  # mondrian_val -> class -> list(scores)
        for i in range(n):
            prob_vec = probs[i]
            prob_dict = {c: float(prob_vec[idx]) for idx, c in enumerate(self.classes_)}
            y = y_calib[i]
            score = float(self.nonconformity_func(prob_dict, y))
            mv = mondrian_vals[i]
            tmp[mv][y].append(score)

        if overwrite:
            self.calib_scores = {}

        # merge tmp into calib_scores
        for mv, class_map in tmp.items():
            if self.mondrian_key is None:
                # use class_map directly at top-level
                if mv != self.pooled_label:
                    logger.debug("Non-empty mondrian_val provided but mondrian_key is None; treating as pooled.")
                for cls, arr in class_map.items():
                    arr_np = np.array(arr, dtype=float)
                    arr_np.sort()
                    if cls in self.calib_scores and not overwrite:
                        merged = np.concatenate([self.calib_scores[cls], arr_np])
                        merged.sort()
                        self.calib_scores[cls] = merged
                    else:
                        self.calib_scores[cls] = arr_np
            else:
                # ensure bucket exists
                bucket = self.calib_scores.get(mv, {})
                for cls, arr in class_map.items():
                    arr_np = np.array(arr, dtype=float)
                    arr_np.sort()
                    if cls in bucket and not overwrite:
                        merged = np.concatenate([bucket[cls], arr_np])
                        merged.sort()
                        bucket[cls] = merged
                    else:
                        bucket[cls] = arr_np
                self.calib_scores[mv] = bucket

        # optionally trim per-bucket/class if sliding window configured
        if self.max_calib_per_bucket is not None:
            self._trim_calibration(self.max_calib_per_bucket)

        # update pooled scores
        self._update_pooled_scores()

    def append_calibration(
        self,
        X_new: Union[np.ndarray, pd.DataFrame],
        y_new: Sequence[str],
        mondrian_vals: Optional[Sequence[str]] = None,
        trim_to: Optional[int] = None,
    ):
        """
        Append calibration examples (for sliding calibration).
        """
        probs = self._ensure_probs(self.model.predict_proba(X_new))
        y_new = np.array([str(y) for y in y_new])
        n = probs.shape[0]
        if mondrian_vals is not None:
            mondrian_vals = np.array([str(v) for v in mondrian_vals])
            if mondrian_vals.shape[0] != n:
                raise ValueError("Length of mondrian_vals must match X_new")
        else:
            mondrian_vals = np.array([self.pooled_label] * n)

        tmp = defaultdict(lambda: defaultdict(list))
        for i in range(n):
            prob_vec = probs[i]
            prob_dict = {c: float(prob_vec[idx]) for idx, c in enumerate(self.classes_)}
            y = y_new[i]
            score = float(self.nonconformity_func(prob_dict, y))
            mv = mondrian_vals[i]
            tmp[mv][y].append(score)

        for mv, class_map in tmp.items():
            if self.mondrian_key is None:
                for cls, arr in class_map.items():
                    arr_np = np.array(arr, dtype=float)
                    if cls in self.calib_scores:
                        merged = np.concatenate([self.calib_scores[cls], arr_np])
                        merged.sort()
                        self.calib_scores[cls] = merged
                    else:
                        arr_np.sort()
                        self.calib_scores[cls] = arr_np
                    # trim if requested
                    if trim_to is not None and self.calib_scores[cls].size > trim_to:
                        self.calib_scores[cls] = self.calib_scores[cls][-trim_to:]
            else:
                bucket = self.calib_scores.get(mv, {})
                for cls, arr in class_map.items():
                    arr_np = np.array(arr, dtype=float)
                    if cls in bucket:
                        merged = np.concatenate([bucket[cls], arr_np])
                        merged.sort()
                        bucket[cls] = merged
                    else:
                        arr_np.sort()
                        bucket[cls] = arr_np
                    if trim_to is not None and bucket[cls].size > trim_to:
                        bucket[cls] = bucket[cls][-trim_to:]
                # reassign bucket
                self.calib_scores[mv] = bucket

        if self.max_calib_per_bucket is not None:
            self._trim_calibration(self.max_calib_per_bucket)
        self._update_pooled_scores()

    def _trim_calibration(self, limit_per_class: int):
        """Trim each class array in each bucket to keep last limit_per_class elements."""
        if self.mondrian_key is None:
            for cls, arr in list(self.calib_scores.items()):
                if arr.size > limit_per_class:
                    self.calib_scores[cls] = arr[-limit_per_class:]
        else:
            for mv, bucket in list(self.calib_scores.items()):
                for cls, arr in list(bucket.items()):
                    if arr.size > limit_per_class:
                        bucket[cls] = arr[-limit_per_class:]
                self.calib_scores[mv] = bucket

    def set_max_calib_per_bucket(self, n: int):
        self.max_calib_per_bucket = int(n)

    # ---------------------------
    # pooled scores / update
    # ---------------------------
    def _update_pooled_scores(self):
        """Compute pooled scores per bucket (for missing_class_strategy='global')."""
        if self.mondrian_key is None:
            # one pooled global
            all_scores = []
            for arr in self.calib_scores.values():
                all_scores.append(arr)
            if len(all_scores) > 0:
                pooled = np.concatenate(all_scores)
                pooled.sort()
                self.pooled_scores[self.pooled_label] = pooled
            else:
                self.pooled_scores[self.pooled_label] = None
        else:
            for mv, bucket in self.calib_scores.items():
                all_scores = []
                for arr in bucket.values():
                    all_scores.append(arr)
                if len(all_scores) > 0:
                    pooled = np.concatenate(all_scores)
                    pooled.sort()
                    self.pooled_scores[mv] = pooled
                else:
                    self.pooled_scores[mv] = None
            # also global pooled across all buckets
            all_scores = []
            for bucket in self.calib_scores.values():
                for arr in bucket.values():
                    all_scores.append(arr)
            if len(all_scores) > 0:
                pooled = np.concatenate(all_scores)
                pooled.sort()
                self.pooled_scores[self.pooled_label] = pooled
            else:
                self.pooled_scores[self.pooled_label] = None

    # ---------------------------
    # p-value computation helpers
    # ---------------------------
    @staticmethod
    def _pval_from_sorted_array(sorted_arr: np.ndarray, score: float) -> float:
        if sorted_arr is None or sorted_arr.size == 0:
            return 0.0
        n = sorted_arr.size
        idx = np.searchsorted(sorted_arr, score, side="right")
        cnt_ge = n - idx
        return float((cnt_ge + 1) / (n + 1))

    def _get_calib_array(self, mondrian_val: str, cls: str) -> Optional[np.ndarray]:
        """Return calibration array for (mondrian_val, cls) or None if missing."""
        if self.mondrian_key is None:
            return self.calib_scores.get(cls, None)
        bucket = self.calib_scores.get(mondrian_val, None)
        if bucket is None:
            return None
        return bucket.get(cls, None)

    def _get_pooled_for_bucket(self, mondrian_val: str) -> Optional[np.ndarray]:
        # prefer bucket-level pooled, fallback to global pooled_label
        if mondrian_val in self.pooled_scores and self.pooled_scores[mondrian_val] is not None:
            return self.pooled_scores[mondrian_val]
        return self.pooled_scores.get(self.pooled_label, None)

    def _pvalues_for_sample(self, prob_vec: np.ndarray, mondrian_val: Optional[str] = None) -> Dict[str, float]:
        prob_dict = {c: float(prob_vec[i]) for i, c in enumerate(self.classes_)}
        pvals = {}
        # if no mondrian_val provided, use pooled_label (global)
        if mondrian_val is None:
            mondrian_val = self.pooled_label
        for cls in self.classes_:
            score = float(self.nonconformity_func(prob_dict, cls))
            arr = self._get_calib_array(mondrian_val, cls)
            if arr is None or arr.size == 0:
                if self.missing_class_strategy == "conservative":
                    p = 0.0
                elif self.missing_class_strategy == "global":
                    pooled = self._get_pooled_for_bucket(mondrian_val)
                    p = self._pval_from_sorted_array(pooled, score) if pooled is not None else 0.0
                elif self.missing_class_strategy == "uniform":
                    # average n across classes in this bucket if possible
                    bucket = self.calib_scores.get(mondrian_val, {}) if self.mondrian_key else self.calib_scores
                    ns = [a.size for a in bucket.values()] if len(bucket) > 0 else [1]
                    avg_n = int(max(1, int(np.mean(ns))))
                    p = float(1.0 / (avg_n + 1))
                else:
                    p = 0.0
            else:
                p = self._pval_from_sorted_array(arr, score)
            pvals[cls] = p
        return pvals

    # ---------------------------
    # Predict (batch)
    # ---------------------------
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        mondrian_vals: Optional[Sequence[str]] = None,
        alpha: float = 0.1,
        return_type: str = "df",
        return_probs: bool = False,
    ) -> Union[pd.DataFrame, List[Dict[str, Any]]]:
        """
        Predict with ICP. If mondrian_key configured, mondrian_vals must be provided
        (list-like length == n_samples), else will use pooled/global bucket.
        """
        probs = self._ensure_probs(self.model.predict_proba(X))
        n = probs.shape[0]
        if mondrian_vals is not None:
            mondrian_vals = np.array([str(v) for v in mondrian_vals])
            if mondrian_vals.shape[0] != n:
                raise ValueError("mondrian_vals length must match X")
        else:
            mondrian_vals = np.array([self.pooled_label] * n)

        results = []
        for i in range(n):
            prob_vec = probs[i]
            mv = mondrian_vals[i]
            pvals = self._pvalues_for_sample(prob_vec, mondrian_val=mv)
            pred_idx = int(np.argmax(prob_vec))
            pred_class = str(self.classes_[pred_idx])
            prediction_set = [c for c, p in pvals.items() if p >= alpha]
            final_label = pred_class if pred_class in prediction_set else "Unknown"
            credibility = float(max(pvals.values())) if len(pvals) > 0 else 0.0
            rec = {
                "predicted": pred_class,
                "pred_prob": float(prob_vec[pred_idx]),
                "p_values": pvals,
                "prediction_set": prediction_set,
                "final_label": final_label,
                "credibility": credibility,
                "mondrian_val": mv,
            }
            if return_probs:
                rec["prob_vec"] = {c: float(prob_vec[i]) for i, c in enumerate(self.classes_)}
            results.append(rec)
        if return_type == "df":
            return self._results_to_df(results)
        return results

    def _results_to_df(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for r in results:
            row = {
                "predicted": r["predicted"],
                "pred_prob": r["pred_prob"],
                "final_label": r["final_label"],
                "credibility": r.get("credibility", None),
                "prediction_set": json.dumps(r.get("prediction_set", []), ensure_ascii=False),
                "p_values": json.dumps(r.get("p_values", {}), ensure_ascii=False),
                "mondrian_val": r.get("mondrian_val", None),
            }
            if "prob_vec" in r:
                row["prob_vec"] = json.dumps(r["prob_vec"], ensure_ascii=False)
            rows.append(row)
        df = pd.DataFrame(rows)
        return df

    # ---------------------------
    # Save / load calibration
    # ---------------------------
    def save_calibration(self, path: str):
        payload = {
            "meta": {
                "classes": self.classes_.tolist(),
                "mondrian": self.mondrian,
                "mondrian_key": self.mondrian_key,
                "missing_class_strategy": self.missing_class_strategy,
            },
            "calibration": {},
        }
        # convert numpy arrays to lists
        if self.mondrian_key is None:
            for cls, arr in self.calib_scores.items():
                payload["calibration"][cls] = arr.tolist()
        else:
            for mv, bucket in self.calib_scores.items():
                payload["calibration"][mv] = {cls: arr.tolist() for cls, arr in bucket.items()}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f)
        logger.info("Saved calibration to %s", path)

    def load_calibration(self, path: str):
        with open(path, "r") as f:
            payload = json.load(f)
        calib = payload.get("calibration", {})
        if self.mondrian_key is None:
            self.calib_scores = {k: np.array(v, dtype=float) for k, v in calib.items()}
        else:
            self.calib_scores = {mv: {cls: np.array(arr, dtype=float) for cls, arr in bucket.items()} for mv, bucket in calib.items()}
        self._update_pooled_scores()
        logger.info("Loaded calibration from %s", path)

    # ---------------------------
    # DB saving helper (flexible)
    # ---------------------------
    def save_results_to_sqlserver(
            self,
            results_df: pd.DataFrame,
            *,
            db_client: Optional[Any] = None,
            connection: Optional[Any] = None,
            connection_string: Optional[str] = None,
            table_name: str = "ConformalResults",
            batch_size: int = 500,
    ):
        """
        Сохранить DataFrame результатов в MS SQL Server.

        Поддерживаемые сценарии:
        - Если передан db_client (модуль/объект с функцией execute(sql, params=None)), используем db_client.execute(insert_sql, params_list).
          Это совместимо с твоим db_client.py.
        - Иначе, можно передать открытое pyodbc соединение/курсор (connection), или connection_string (ODBC).
        """
        # нормализуем DataFrame: оставляем только разрешённые столбцы
        allowed_cols = ["predicted", "pred_prob", "final_label", "credibility", "prediction_set", "p_values",
                        "prob_vec", "mondrian_val"]
        cols = [c for c in results_df.columns if c in allowed_cols]
        if len(cols) == 0:
            raise ValueError("No valid columns to write to SQL. Expected one of: %s" % ", ".join(allowed_cols))

        df_to_write = results_df[cols].astype(object).where(pd.notnull(results_df[cols]), None)

        # --- Вариант A: использовать db_client.execute(sql, params) ---
        if db_client is not None:
            # подготовим параметры: список кортежей
            rows = [tuple(r) for r in df_to_write.values.tolist()]
            placeholders = ", ".join(["?"] * len(cols))
            col_list = ", ".join(cols)
            insert_sql = f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders})"
            try:
                # твоя функция execute умеет принимать params как список кортежей и выполнит executemany
                logger.info("Writing %d rows to %s via provided db_client.execute()", len(rows), table_name)
                db_client.execute(insert_sql, rows)
                logger.info("Write complete via db_client")
                return
            except Exception as e:
                logger.exception("db_client.execute failed: %s", e)
                raise

        # --- Вариант B: если передан pyodbc connection / cursor ---
        if connection is not None:
            try:
                import pyodbc
                is_cursor = hasattr(connection, "execute") and not hasattr(connection, "commit")
                cursor = connection if is_cursor else connection.cursor()
                placeholders = ", ".join(["?"] * len(cols))
                col_list = ", ".join(cols)
                insert_sql = f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders})"
                batch = []
                for i, row in df_to_write.iterrows():
                    batch.append(tuple(row[c] for c in cols))
                    if len(batch) >= batch_size:
                        cursor.fast_executemany = True
                        cursor.executemany(insert_sql, batch)
                        batch = []
                if batch:
                    cursor.fast_executemany = True
                    cursor.executemany(insert_sql, batch)
                if not is_cursor:
                    connection.commit()
                logger.info("Inserted %d rows into %s using provided connection/cursor", len(df_to_write), table_name)
                return
            except Exception as e:
                logger.exception("Writing via provided connection failed: %s", e)
                raise

        # --- Вариант C: открыть pyodbc по connection_string ---
        if connection_string is not None:
            try:
                import pyodbc
                conn = pyodbc.connect(connection_string, autocommit=False)
                cursor = conn.cursor()
                placeholders = ", ".join(["?"] * len(cols))
                col_list = ", ".join(cols)
                insert_sql = f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders})"
                batch = []
                for i, row in df_to_write.iterrows():
                    batch.append(tuple(row[c] for c in cols))
                    if len(batch) >= batch_size:
                        cursor.fast_executemany = True
                        cursor.executemany(insert_sql, batch)
                        batch = []
                if batch:
                    cursor.fast_executemany = True
                    cursor.executemany(insert_sql, batch)
                conn.commit()
                cursor.close()
                conn.close()
                logger.info("Inserted %d rows into %s using connection_string", len(df_to_write), table_name)
                return
            except Exception as e:
                logger.exception("Writing via connection_string failed: %s", e)
                raise

        raise ValueError("No db_client, connection, or connection_string provided. One is required to write to DB.")

    def _write_using_cursor(self, cursor: Any, df: pd.DataFrame, table_name: str, cols: List[str], batch_size: int):
        # Build insert SQL
        placeholders = ", ".join(["?"] * len(cols))
        col_list = ", ".join(cols)
        insert_sql = f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders})"
        batch = []
        for i, row in df.iterrows():
            batch.append(tuple(row[c] for c in cols))
            if len(batch) >= batch_size:
                cursor.fast_executemany = True
                cursor.executemany(insert_sql, batch)
                batch = []
        if batch:
            cursor.fast_executemany = True
            cursor.executemany(insert_sql, batch)
        logger.info("Inserted %d rows into %s", len(df), table_name)

    # ---------------------------
    # Helpers
    # ---------------------------
    def _ensure_probs(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=float)
        if probs.ndim != 2 or probs.shape[1] != self.classes_.size:
            raise ValueError(f"predict_proba must return shape (n_samples, n_classes={self.classes_.size}), got {probs.shape}")
        return probs