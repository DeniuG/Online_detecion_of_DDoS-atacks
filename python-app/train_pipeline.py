import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import pickle
import numpy as np
import pandas as pd
import random
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings("ignore")
from db_client import connect, read_query

from models.models import KerasModelSklearnAdapter, EnsembleManager
from models import utils as utils
# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("combined_fixed")
RNG = 42
np.random.seed(RNG)
random.seed(RNG)
OUTPUT_DIR = os.path.join(os.getcwd(), "data_py")
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ---------------- Config for binary training ----------------
UNDERSAMPLE_RATIO = 10 # neg:pos when undersampling negatives for binary training
BINARY_DESIRED_PRECISION = 0.90
TOP_K_FALLBACK = 100
# ---------------- Load data ----------------
logger.info("Loading WindowFeaturesExtended...")
rows = read_query("SELECT * FROM WindowFeaturesExtended")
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
# parse datetime
if 'WindowStart' in df.columns:
    df['WindowStart'] = pd.to_datetime(df['WindowStart'], errors='coerce')
# ---------------- Preprocessing & feature engineering ----------------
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
logger.info("Before fillna: dtypes=%s", df.dtypes.to_dict())
logger.debug("Fill map keys count=%d protected=%s", len(fill_map), protected)
df = df.fillna(0.0)
logger.info("Before fillna: dtypes=%s", df.dtypes.to_dict())
logger.debug("Fill map keys count=%d protected=%s", len(fill_map), protected)
# ---------------- Prepare X, y and split ----------------
y = df['Label']
X = df.drop(columns=['Label'])
if 'WindowFeaturesID' in df.columns:
    # используем оригинальную колонку WindowFeaturesID из df (если она есть)
    wf_ids_all = df['WindowFeaturesID'].astype(int).values
else:
    # иначе используем индекс DataFrame как идентификатор
    wf_ids_all = df.index.astype(int).values
logger.info("Preserved wf_ids_all (len=%d)", len(wf_ids_all))
use_windowstart_for_split = 'WindowStart' in df.columns
# remove time/leak cols if present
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
# ---------------- Per-class 80/20 split (requested) ----------------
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
wf_ids_test = wf_ids_all[test_idx].astype(int)
wf_ids_train = wf_ids_all[train_idx].astype(int)
logger.info("wf_ids_test sample (first 20): %s", wf_ids_test[:20].tolist())
y_train_raw = y.iloc[train_idx].copy()
y_test_raw = y.iloc[test_idx].copy()
logger.info("Using per-class 80/20 stratified split (per-class).")
logger.info(" - Per-class split -> Train: %d, Test: %d", len(X_train), len(X_test))
train_counts_sample = y_train_raw.value_counts().to_dict()
test_counts_sample = y_test_raw.value_counts().to_dict()
logger.info("Per-class counts in train (sample): %s", dict(list(train_counts_sample.items())[:18]))
logger.info("Per-class counts in test (sample): %s", dict(list(test_counts_sample.items())[:18]))
all_labels = set(y.unique())
present_train = set(y_train_raw.unique())
present_test = set(y_test_raw.unique())
missing_overall = all_labels - (present_train.union(present_test))
if missing_overall:
    logger.warning("Labels present in original data but absent in both train and test: %s", missing_overall)
# ---------------- Label encoding and numeric columns
label_encoder = LabelEncoder()
label_encoder.fit(y) # fit on full labels for stable mapping
y_train = label_encoder.transform(y_train_raw)
y_test = label_encoder.transform(y_test_raw)
n_classes = len(label_encoder.classes_)
logger.info("Label classes: %s", list(label_encoder.classes_))
# numeric features only
numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
X_train = X_train[numeric_cols].astype(float)
X_test = X_test[numeric_cols].astype(float)
feature_names = numeric_cols
logger.info("Using %d numeric features", len(feature_names))
# ---------------- Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# ---------------- class weights & save split
classes_present = np.unique(y_train)
if len(classes_present) > 0:
    cw = compute_class_weight('balanced', classes=classes_present, y=y_train)
    class_weight_map = dict(zip(classes_present, cw))
else:
    class_weight_map = {}
sample_weight = np.array([class_weight_map.get(c, 1.0) for c in y_train])
logger.info("Class weights computed for present classes")
split_obj = {
    "X_train_scaled": X_train_scaled,
    "X_test_scaled": X_test_scaled,
    "y_train": y_train,
    "y_test": y_test,
    "label_encoder": label_encoder,
    "scaler": scaler,
    "feature_names": feature_names,
    "wf_ids_all": wf_ids_all,
    "wf_ids_test": wf_ids_test,
    "wf_ids_train": wf_ids_train,
    "y_train_raw": y_train_raw,
    "y_test_raw": y_test_raw,
    "class_weight_map": class_weight_map,
    "sample_weight": sample_weight
}
with open(os.path.join(OUTPUT_DIR, "train_test_split.pkl"), "wb") as f:
    pickle.dump(split_obj, f)
logger.info("Saved train/test split (dict) to %s", os.path.join(OUTPUT_DIR, "train_test_split.pkl"))

from train_models import train_all
train_all(split_obj, OUTPUT_DIR, RNG, logger, UNDERSAMPLE_RATIO, BINARY_DESIRED_PRECISION, TOP_K_FALLBACK)