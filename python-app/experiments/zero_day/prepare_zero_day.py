#!/usr/bin/env python3
# prepare_zero_day.py (fixed input handling)
import pickle, os
import argparse
import json
import logging
from datetime import datetime
from typing import List, Optional, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("prepare_zero_day")

DEFAULT_EXCLUDED = ["drdos_udp", "webddos"]  # sensible defaults for your labels


def load_input(path: str) -> pd.DataFrame:
    """
    Robust loader for pkl/csv/parquet/json inputs.
    Special handling for pickles that contain ML split dicts like:
    { 'X_train_scaled', 'X_test_scaled', 'y_train', 'y_test', 'feature_names', 'wf_ids_*', ... }
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    # helper to safe cast to ndarray
    def to_arr(x):
        if isinstance(x, (np.ndarray, pd.Series, list)):
            return np.asarray(x)
        return x

    # load by extension
    if path.endswith(".pkl") or path.endswith(".pkl.gz"):
        obj = pd.read_pickle(path)
    elif path.endswith(".parquet"):
        return pd.read_parquet(path)
    elif path.endswith(".csv") or path.endswith(".csv.gz"):
        return pd.read_csv(path)
    elif path.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    elif path.endswith(".json"):
        return pd.read_json(path)
    else:
        raise RuntimeError("Unsupported input file format")

    # already a DataFrame -> done
    if isinstance(obj, pd.DataFrame):
        return obj

    # if dict-like, attempt to reconstruct a DataFrame
    if isinstance(obj, dict):
        keys = set(obj.keys())

        # Case: classical split dict with X_train/_test and y_train/_test
        if ("X_train_scaled" in obj or "X_train" in obj) and ("X_test_scaled" in obj or "X_test" in obj) and "y_train" in obj and "y_test" in obj:
            # prefer scaled keys if present
            X_train = obj.get("X_train_scaled", obj.get("X_train"))
            X_test = obj.get("X_test_scaled", obj.get("X_test"))
            y_train = obj["y_train"]
            y_test = obj["y_test"]

            X_train = to_arr(X_train)
            X_test = to_arr(X_test)
            y_train = to_arr(y_train)
            y_test = to_arr(y_test)

            try:
                X = np.concatenate([X_train, X_test], axis=0)
            except Exception as e:
                raise RuntimeError(f"Could not concatenate X_train/X_test: {e}")
            try:
                y = np.concatenate([y_train, y_test], axis=0)
            except Exception as e:
                raise RuntimeError(f"Could not concatenate y_train/y_test: {e}")

            if X.ndim != 2:
                raise RuntimeError(f"Reconstructed X has unexpected shape {getattr(X, 'shape', None)}")

            feature_names = obj.get("feature_names")
            if feature_names is None:
                # fallback to generated names
                feature_names = [f"f{i}" for i in range(X.shape[1])]
            # ensure enough names
            if len(feature_names) != X.shape[1]:
                # if feature_names is array-like shorter/longer, still allow but log warning
                logger.warning("feature_names length (%d) != n_features (%d). Using generated names.",
                               len(feature_names) if feature_names is not None else 0, X.shape[1])
                feature_names = [f"f{i}" for i in range(X.shape[1])]

            df = pd.DataFrame(X, columns=feature_names)
            # if y is one-hot or 2D, try to reduce to single label
            y_arr = np.asarray(y)
            if y_arr.ndim == 2 and y_arr.shape[1] > 1:
                # try argmax (common for one-hot)
                logger.info("y appears two-dimensional; converting to labels via argmax.")
                y_lbl = np.argmax(y_arr, axis=1)
            else:
                y_lbl = y_arr.ravel()
            df["label"] = y_lbl

            # attach wf ids if present
            if "wf_ids_all" in obj:
                wf = to_arr(obj["wf_ids_all"])
                if len(wf) == len(df):
                    df["wf_id"] = wf
            else:
                # try combining train/test ids if present
                wf_train = obj.get("wf_ids_train")
                wf_test = obj.get("wf_ids_test")
                if wf_train is not None and wf_test is not None:
                    wf_train = to_arr(wf_train)
                    wf_test = to_arr(wf_test)
                    try:
                        wf_all = np.concatenate([wf_train, wf_test], axis=0)
                        if len(wf_all) == len(df):
                            df["wf_id"] = wf_all
                    except Exception:
                        pass

            return df

        # Case: single X,y present
        if "X" in obj and "y" in obj:
            X = to_arr(obj["X"])
            y = to_arr(obj["y"])
            if X.ndim != 2:
                raise RuntimeError(f"X has unexpected shape {getattr(X, 'shape', None)}")
            feature_names = obj.get("feature_names") or [f"f{i}" for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=feature_names)
            y_arr = np.asarray(y)
            if y_arr.ndim == 2 and y_arr.shape[1] > 1:
                y_lbl = np.argmax(y_arr, axis=1)
            else:
                y_lbl = y_arr.ravel()
            df["label"] = y_lbl
            return df

        # if there is a DataFrame somewhere inside the dict -> return it
        for v in obj.values():
            if isinstance(v, pd.DataFrame):
                return v

        # last attempt: try to convert dict to DataFrame (will fail for nested arrays)
        try:
            return pd.DataFrame(obj)
        except Exception as e:
            raise RuntimeError(
                "Pickle contained a dict but no DataFrame could be extracted. "
                f"Found keys: {list(obj.keys())}. Error when converting to DataFrame: {e}"
            )

    # arrays / lists fallback
    if isinstance(obj, (list, np.ndarray)):
        try:
            return pd.DataFrame(obj)
        except Exception as e:
            raise RuntimeError(f"Loaded object is list/ndarray but couldn't convert to DataFrame: {e}")

    raise RuntimeError(f"Loaded object of unsupported type: {type(obj)}")



def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    if not hasattr(df, "columns"):
        return None
    candidates = ["label", "Label", "attack", "attack_type", "traffic_type", "class", "Class", "label_name"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: look for column with small cardinality and string values
    for c in df.columns:
        if df[c].dtype == object:
            nunique = df[c].nunique(dropna=True)
            if 2 <= nunique <= 200:
                return c
    return None


def prepare_splits(df: pd.DataFrame, label_col: str, excluded: List[str],
                   val_size: float, test_size: float, random_state: int,
                   out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # normalize label strings
    df[label_col] = df[label_col].astype(str).str.strip()

    # list unique labels (for user awareness)
    unique_labels = sorted(df[label_col].unique().tolist())
    logger.info("Detected %d unique labels. Sample: %s", len(unique_labels), unique_labels[:50])

    # zero_day set = rows where label in excluded
    excluded_set = set([str(x).strip() for x in excluded])
    is_zero = df[label_col].isin(excluded_set)
    zero_df = df[is_zero].copy()
    rest_df = df[~is_zero].copy()

    logger.info("Excluded types (zero-day): %s -> zero_day rows: %d, remaining rows: %d",
                excluded_set, len(zero_df), len(rest_df))

    if len(zero_df) == 0:
        logger.warning("Zero-day test set is EMPTY (no rows with excluded labels). Check label names and casing.")
    # Split rest_df into train / temp (val+test)
    if len(rest_df) < 10:
        raise RuntimeError("Not enough rows in remaining data after exclusion to split train/val/test")

    train_df, temp_df = train_test_split(rest_df, test_size=(val_size + test_size), stratify=rest_df[label_col], random_state=random_state)
    # Now split temp into val and known_test
    val_rel = val_size / (val_size + test_size) if (val_size + test_size) > 0 else 0.5
    val_df, known_test_df = train_test_split(temp_df, test_size=(1 - val_rel), stratify=temp_df[label_col], random_state=random_state + 1)

    # Mixed test = known_test + zero_df (zero_day examples mixed)
    mixed_test_df = pd.concat([known_test_df, zero_df], axis=0)
    # shuffle preserving reproducibility
    mixed_test_df = mixed_test_df.sample(frac=1.0, random_state=random_state + 2).reset_index(drop=True)

    # Save
    train_path = os.path.join(out_dir, "train_set.csv")
    val_path = os.path.join(out_dir, "val_set.csv")
    zero_path = os.path.join(out_dir, "zero_day_test.csv")
    mixed_path = os.path.join(out_dir, "mixed_test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    zero_df.to_csv(zero_path, index=False)
    mixed_test_df.to_csv(mixed_path, index=False)

    logger.info("Saved splits: train=%s (%d rows), val=%s (%d rows), zero=%s (%d rows), mixed=%s (%d rows)",
                train_path, len(train_df),
                val_path, len(val_df),
                zero_path, len(zero_df),
                mixed_path, len(mixed_test_df))

    # ---- NEW: save a pickle-compatible split object used by downstream pipeline ----
    try:
        # determine feature names as "all columns except label and wf_id"
        feature_names = [c for c in df.columns if c != label_col and c not in ("wf_id",)]

        split_obj = {
            "X_train": train_df[feature_names].values if feature_names and all(c in train_df.columns for c in feature_names) else train_df.drop(columns=[label_col, "wf_id"], errors='ignore').values,
            "X_test": val_df[feature_names].values if feature_names and all(c in val_df.columns for c in feature_names) else val_df.drop(columns=[label_col, "wf_id"], errors='ignore').values,
            "y_train": train_df[label_col].astype(str).values,
            "y_test": val_df[label_col].astype(str).values,
            "feature_names": feature_names,
            "wf_ids_train": train_df.get("wf_id").tolist() if "wf_id" in train_df.columns else None,
            "wf_ids_test": val_df.get("wf_id").tolist() if "wf_id" in val_df.columns else None,
            "classes_": sorted(list(set(train_df[label_col].astype(str).unique()).union(set(val_df[label_col].astype(str).unique()))))
        }
        pkl_path = os.path.join(out_dir, "train_test_split.pkl")
        with open(pkl_path, "wb") as pf:
            pickle.dump(split_obj, pf, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved split pickle to %s", pkl_path)
    except Exception as e:
        logger.warning("Failed to save split pickle: %s", e)
        pkl_path = None

    return {
        "train": train_path,
        "val": val_path,
        "zero": zero_path,
        "mixed": mixed_path,
        "split_pkl": pkl_path,
        "unique_labels": unique_labels,
        "counts": {
            "train": len(train_df),
            "val": len(val_df),
            "zero": len(zero_df),
            "mixed": len(mixed_test_df),
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to features/flows dataset (csv/parquet/pkl)")
    parser.add_argument("--out-dir", "-o", required=True, help="Output directory for generated sets")
    parser.add_argument("--exclude", "-e", nargs="+", default=DEFAULT_EXCLUDED, help="Labels to exclude (zero-day).")
    parser.add_argument("--val-size", type=float, default=0.2, help="Fraction for validation (of remainder after exclusion).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction for test (of remainder after exclusion).")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--label-col", type=str, default=None, help="Optional: force label column name.")
    parser.add_argument("--run-name", type=str, default="zero_day_preparation")
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args()

    logger.info("Loading dataset from %s", args.input)
    df = load_input(args.input)
    raw_obj = None
    if args.input.endswith(".pkl"):
        try:
            raw_obj = pd.read_pickle(args.input)
        except Exception as _:
            raw_obj = None

    # Если метки выглядят как числовые коды (строки цифр или ints) — попытаемся восстановить "человеческие" имена
    def looks_like_numeric_codes(series: pd.Series) -> bool:
        # строковые цифры или целые
        if pd.api.types.is_integer_dtype(series) or pd.api.types.is_float_dtype(series):
            return True
        # если строки, но все содержат только цифры
        if pd.api.types.is_object_dtype(series):
            s = series.dropna().astype(str)
            return s.map(lambda x: x.isdigit()).all() if len(s) > 0 else False
        return False

    # Попытка найти label_encoder / mapping в исходном объекте (если он был dict)
    label_mapping_source = None
    if isinstance(raw_obj, dict):
        for key in ("label_encoder", "le", "encoder", "label_map", "label_mapping", "mapping"):
            if key in raw_obj:
                label_mapping_source = raw_obj[key]
                break
        # иногда mapping лежит в словаре под ключом 'classes_' или 'classes'
        if label_mapping_source is None and "classes_" in raw_obj:
            label_mapping_source = raw_obj["classes_"]

    # Если найден источник маппинга и метки выглядят как коды — применяем преобразование
    if label_mapping_source is not None:
        # отложим применение до после определения label_col, но подготовим логический флаг
        recovered_label_source = label_mapping_source
    else:
        recovered_label_source = None

    # далее -- вызов detect_label_column останется как раньше
    label_col = args.label_col or detect_label_column(df)
    if label_col is None:
        logger.error("Could not detect label column automatically. Provide --label-col explicitly.")
        return

    # Если у нас есть recovered_label_source и колонка выглядит как коды — пытаемся применить обратное преобразование
    if recovered_label_source is not None and looks_like_numeric_codes(df[label_col]):
        try:
            # sklearn LabelEncoder-like object
            if hasattr(recovered_label_source, "inverse_transform") and hasattr(recovered_label_source, "classes_"):
                # убедимся, что подаём числовые коды (int)
                try:
                    codes = df[label_col].astype(int).values
                except Exception:
                    # если коды уже в ином формате, попробуем передать как есть
                    codes = df[label_col].values
                # inverse_transform может ожидать 1d array-like
                human_labels = recovered_label_source.inverse_transform(codes)
                df[label_col] = human_labels.astype(str)
                logger.info("Applied LabelEncoder.inverse_transform from pickle to restore human-readable labels.")
            # если источник — массив classes_ (list/ndarray), где индекс = код
            elif isinstance(recovered_label_source, (list, tuple, np.ndarray)) and len(recovered_label_source) > 0:
                try:
                    codes = df[label_col].astype(int)
                    mapping = {i: str(v) for i, v in enumerate(recovered_label_source)}
                    df[label_col] = codes.map(lambda x: mapping.get(int(x), str(x)))
                    logger.info("Applied classes_ array mapping from pickle to restore labels.")
                except Exception as e:
                    logger.warning("Couldn't apply classes_ mapping: %s", e)
            # если источник — явный dict {code: name} или {name:code}
            elif isinstance(recovered_label_source, dict):
                # пытаемся оба варианта: {code: name} или {name:code}
                # сначала keys -> int?
                try:
                    # ключи могут быть строками чисел
                    mapped = {}
                    for k, v in recovered_label_source.items():
                        try:
                            mapped[int(k)] = str(v)
                        except Exception:
                            mapped[str(k)] = str(v)

                    # применяем mapping: пытаемся преобразовать к int, если не выходит — ищем по строке
                    def map_label(x):
                        try:
                            return mapped.get(int(x), mapped.get(str(x), str(x)))
                        except Exception:
                            return mapped.get(str(x), str(x))

                    df[label_col] = df[label_col].map(map_label).astype(str)
                    logger.info("Applied dict label mapping from pickle to restore labels.")
                except Exception as e:
                    logger.warning("Couldn't apply dict label mapping: %s", e)
            else:
                logger.debug("Found label mapping object but did not recognise its type (%s).",
                             type(recovered_label_source))
        except Exception as e:
            logger.warning("Failed to recover human-readable labels from pickle: %s", e)
    # safer logging: if not a DataFrame, show type and exit with helpful message
    if not isinstance(df, pd.DataFrame):
        logger.error("Loaded object is not a pandas DataFrame (type=%s). Aborting.", type(df))
        return

    logger.info("Loaded dataset shape %s", df.shape)

    # detect label column
    label_col = args.label_col or detect_label_column(df)
    if label_col is None:
        logger.error("Could not detect label column automatically. Provide --label-col explicitly.")
        return
    logger.info("Using label column: %s", label_col)

    # prepare files
    meta = prepare_splits(df, label_col, args.exclude, args.val_size, args.test_size, args.random_state, args.out_dir)

    # write a local manifest (no DB)
    manifest = {
        "run_name": args.run_name,
        "params": {
            "input": os.path.abspath(args.input),
            "exclude": args.exclude,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "random_state": args.random_state,
        },
        "files": meta,
        "notes": args.notes,
        "created_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)

    logger.info("Wrote manifest to %s", manifest_path)
    logger.info("prepare_zero_day finished.")


if __name__ == "__main__":
    main()
