import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import pickle
from datetime import datetime
import numpy as np
import pandas as pd
import random
import shap
import logging
from collections import Counter
import sklearn
import inspect
from sklearn.model_selection import train_test_split, StratifiedKFold, ParameterSampler, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, \
    precision_recall_curve
from sklearn.ensemble import RandomForestClassifier, IsolationForest, AdaBoostClassifier
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_class_weight
from sklearn.base import is_classifier, ClassifierMixin
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LSTM, Conv1D, MaxPooling1D, Flatten, MultiHeadAttention, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.saving import register_keras_serializable
from sklearn.preprocessing import StandardScaler as _StandardScaler
from xgboost import XGBClassifier as _XGBClassifier
from imblearn.over_sampling import RandomOverSampler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
from models.models import KerasModelSklearnAdapter, EnsembleManager
from models import utils as utils
import json
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier, RUSBoostClassifier
import torch
from torch import nn
import torch.optim as optim
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from tensorflow.keras import Input, Model
import optuna
@register_keras_serializable()
def focal_loss(y_true, y_pred):
    gamma = 2.0
    alpha = 0.25
    import tensorflow as tf
    y_true = tf.cast(y_true, tf.int32)
    y_true_one = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])
    prob = tf.reduce_sum(y_true_one * y_pred, axis=-1)
    loss_val = -alpha * (1 - prob) ** gamma * tf.math.log(tf.clip_by_value(prob, 1e-9, 1.0))
    return tf.reduce_mean(loss_val)
def train_all(split_obj, output_dir, rng, logger, undersample_ratio, binary_desired_precision, top_k_fallback):
    X_train_scaled = split_obj["X_train_scaled"]
    X_test_scaled = split_obj["X_test_scaled"]
    y_train = split_obj["y_train"]
    y_test = split_obj["y_test"]
    label_encoder = split_obj["label_encoder"]
    scaler = split_obj["scaler"]
    feature_names = split_obj["feature_names"]
    wf_ids_all = split_obj["wf_ids_all"]
    wf_ids_test = split_obj["wf_ids_test"]
    wf_ids_train = split_obj["wf_ids_train"]
    y_train_raw = split_obj["y_train_raw"]
    y_test_raw = split_obj["y_test_raw"]
    class_weight_map = split_obj["class_weight_map"]
    sample_weight = split_obj["sample_weight"]
    n_classes = len(label_encoder.classes_)
    # FIXED: Remove leaking target columns and IDs from features to prevent bias
    to_remove_names = ['Label', 'LabelConfirmed', 'WindowFeaturesID']
    to_remove_idxs = [feature_names.index(name) for name in to_remove_names if name in feature_names]
    if to_remove_idxs:
        keep_idxs = [i for i in range(X_train_scaled.shape[1]) if i not in to_remove_idxs]
        X_train_scaled = X_train_scaled[:, keep_idxs]
        X_test_scaled = X_test_scaled[:, keep_idxs]
        feature_names = [feature_names[i] for i in keep_idxs]
        logger.info("Removed leaking/ID columns %s from features. New shape: %s", to_remove_names, X_train_scaled.shape)
    X_train_res = X_train_scaled
    y_train_res = y_train
    sample_weight_res = sample_weight
    logger.info("Class distribution on original train: %s", Counter(y_train_res))
    rf_path = os.path.join(output_dir, "rf.pkl")
    rf_final_path = os.path.join(output_dir, "rf_final.pkl")
    xgb_base_path = os.path.join(output_dir, "xgb_base.pkl")
    xgb_final_path = os.path.join(output_dir, "xgb_final.pkl")
    mlp_path = os.path.join(output_dir, "mlp_model.keras")
    mlp_final_path = os.path.join(output_dir, "mlp_final.keras")
    eec_path = os.path.join(output_dir, "eec.pkl")
    meta_stack_path = os.path.join(output_dir, "meta_stack.pkl")
    top_feature_idxs_path = os.path.join(output_dir, "top_feature_idxs.pkl")
    svm_path = os.path.join(output_dir, "svm.pkl")
    logreg_path = os.path.join(output_dir, "logreg.pkl")
    nb_path = os.path.join(output_dir, "nb.pkl")
    dt_path = os.path.join(output_dir, "dt.pkl")
    dt_final_path = os.path.join(output_dir, "dt_final.pkl")
    knn_path = os.path.join(output_dir, "knn.pkl")
    catboost_path = os.path.join(output_dir, "catboost.pkl")
    catboost_final_path = os.path.join(output_dir, "catboost_final.pkl")
    adaboost_path = os.path.join(output_dir, "adaboost.pkl")
    adaboost_final_path = os.path.join(output_dir, "adaboost_final.pkl")
    lstm_path = os.path.join(output_dir, "lstm.keras")
    att_lstm_path = os.path.join(output_dir, "att_lstm.keras")
    cnn_path = os.path.join(output_dir, "cnn.keras")
    lightgbm_path = os.path.join(output_dir, "lightgbm.pkl")
    lightgbm_final_path = os.path.join(output_dir, "lightgbm_final.pkl")
    patchtst_path = os.path.join(output_dir, "patchtst.keras")
    if os.path.exists(rf_path):
        logger.info("RF already trained. Loading %s...", rf_path)
        with open(rf_path, "rb") as f:
            rf = pickle.load(f)
    else:
        logger.info("Optimizing and training RandomForest with Optuna...")
        def objective_rf(trial):
            n_estimators = trial.suggest_int('n_estimators', 100, 500)
            max_depth = trial.suggest_int('max_depth', 5, 15)
            min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
            min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 5)
            rf_opt = BalancedRandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                                                    sampling_strategy='all', replacement=False, random_state=rng, n_jobs=-1)
            score = cross_val_score(rf_opt, X_train_res, y_train_res, cv=3, scoring='f1_macro').mean()
            return score
        study_rf = optuna.create_study(direction='maximize')
        study_rf.optimize(objective_rf, n_trials=20)
        best_params_rf = study_rf.best_params
        rf = BalancedRandomForestClassifier(**best_params_rf, sampling_strategy='all', replacement=False, random_state=rng, n_jobs=-1)
        rf.fit(X_train_res, y_train_res)
        with open(rf_path, "wb") as f:
            pickle.dump(rf, f)
    rf_pred = rf.predict(X_test_scaled)
    rf_proba = rf.predict_proba(X_test_scaled)
    try:
        y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))
    except Exception:
        y_test_bin = np.empty((len(y_test), 0))
    rf_metrics = {
        "Precision": precision_score(y_test, rf_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, rf_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, rf_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, rf_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, rf_proba, multi_class='ovr') if rf_proba.shape[1] > 1 else np.nan
    }
    logger.info("RF metrics: %s", rf_metrics)
    try:
        model_version = f"rf_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'model': 'BalancedRandomForest', 'n_estimators': rf.get_params().get('n_estimators', None),
               'max_depth': rf.get_params().get('max_depth', None)}
        utils.log_model_version_sql(model_version, description="BalancedRandomForest base model (numeric features)",
                                    config={'params': cfg, 'metrics': rf_metrics})
        logger.info("Logged RF model version to ModelVersions: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log RF model version: %s", e)
    if os.path.exists(xgb_base_path):
        logger.info("XGB base already trained. Loading %s...", xgb_base_path)
        with open(xgb_base_path, "rb") as f:
            xgb = pickle.load(f)
    else:
        logger.info("Optimizing and training XGBoost (base) with Optuna...")
        X_tr_sub, X_val, y_tr_sub, y_val = train_test_split(X_train_res, y_train_res, test_size=0.15, stratify=y_train_res,
                                                            random_state=rng)
        def objective_xgb(trial):
            n_estimators = trial.suggest_int('n_estimators', 500, 1000)
            learning_rate = trial.suggest_float('learning_rate', 0.01, 0.1, log=True)
            max_depth = trial.suggest_int('max_depth', 5, 10)
            reg_lambda = trial.suggest_float('reg_lambda', 0.5, 2.0)
            reg_alpha = trial.suggest_float('reg_alpha', 0.1, 1.0)
            subsample = trial.suggest_float('subsample', 0.7, 1.0)
            colsample_bytree = trial.suggest_float('colsample_bytree', 0.7, 1.0)
            xgb_opt = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, reg_lambda=reg_lambda, reg_alpha=reg_alpha, subsample=subsample,
                                    colsample_bytree=colsample_bytree, random_state=rng, n_jobs=-1, objective='multi:softprob',
                                    num_class=n_classes, eval_metric='mlogloss', use_label_encoder=False)
            xgb_opt.fit(X_tr_sub, y_tr_sub, eval_set=[(X_val, y_val)], verbose=False)
            val_preds = xgb_opt.predict(X_val)
            score = f1_score(y_val, val_preds, average='macro')
            return score
        study_xgb = optuna.create_study(direction='maximize')
        study_xgb.optimize(objective_xgb, n_trials=20)
        best_params_xgb = study_xgb.best_params
        sw_tr = np.array([class_weight_map.get(c, 1.0) for c in y_tr_sub]) if len(class_weight_map) > 0 else None
        xgb = XGBClassifier(**best_params_xgb, random_state=rng, n_jobs=-1, objective='multi:softprob',
                            num_class=n_classes, eval_metric='mlogloss', use_label_encoder=False)
        xgb.fit(X_tr_sub, y_tr_sub, sample_weight=sw_tr, eval_set=[(X_val, y_val)], verbose=False)
        with open(xgb_base_path, "wb") as f:
            pickle.dump(xgb, f)
    logger.info("Calibrating XGBoost probabilities (sigmoid)...")
    try:
        calibrator = CalibratedClassifierCV(xgb, method='sigmoid', cv=3)
        calibrator.fit(X_train_res, y_train_res)
        xgb_cal_proba = calibrator.predict_proba(X_test_scaled)
    except Exception as e:
        logger.warning("Calibration failed, using raw probabilities: %s", e)
        try:
            xgb_cal_proba = xgb.predict_proba(X_test_scaled)
        except Exception:
            xgb_cal_proba = np.zeros((len(X_test_scaled), n_classes))
    xgb_pred = np.argmax(xgb_cal_proba, axis=1)
    xgb_metrics = {
        "Precision": precision_score(y_test, xgb_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, xgb_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, xgb_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, xgb_cal_proba,
                                          average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, xgb_cal_proba, multi_class='ovr') if xgb_cal_proba.shape[1] > 1 else np.nan
    }
    logger.info("XGB (base) metrics: %s", xgb_metrics)
    try:
        model_version = f"xgb_base_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': xgb.get_params().get('n_estimators', None),
               'learning_rate': xgb.get_params().get('learning_rate', None)}
        utils.log_model_version_sql(model_version, description="XGB base (pre-calibration)",
                                    config={'params': cfg, 'metrics': xgb_metrics})
        logger.info("Logged XGB base model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log XGB base version: %s", e)
    try:
        classes_arr = np.unique(y_train_res)
        cw = compute_class_weight(class_weight='balanced', classes=classes_arr, y=y_train_res)
        class_weight_for_keras = {int(c): float(w) for c, w in zip(classes_arr, cw)}
        logger.info("Computed class_weight_for_keras from y_train_res: %s", class_weight_for_keras)
    except Exception as e:
        class_weight_for_keras = None
        logger.warning("Failed to compute class weights for keras: %s", e)
    if isinstance(class_weight_for_keras, dict):
        max_w = 100.0
        for k in list(class_weight_for_keras.keys()):
            if class_weight_for_keras[k] > max_w:
                logger.info("Clipping class weight for %s from %s to %s", k, class_weight_for_keras[k], max_w)
                class_weight_for_keras[k] = max_w
    if len(X_train_res) > 1000:
        X_mlp_tr, X_mlp_val, y_mlp_tr, y_mlp_val = train_test_split(X_train_res, y_train_res, test_size=0.15,
                                                                    stratify=y_train_res, random_state=rng)
    else:
        X_mlp_tr, X_mlp_val, y_mlp_tr, y_mlp_val = X_train_res, X_train_res[:1], y_train_res, y_train_res[:1]
    callbacks = [EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
                 ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)]
    if os.path.exists(mlp_path):
        logger.info("MLP already trained. Loading %s...", mlp_path)
        mlp = load_model(mlp_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
    else:
        logger.info("Optimizing and training MLP with Optuna...")
        def objective_mlp(trial):
            lr = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
            dropout1 = trial.suggest_float('dropout1', 0.1, 0.5)
            dropout2 = trial.suggest_float('dropout2', 0.1, 0.5)
            mlp_opt = Sequential([
                Dense(256, activation='relu', input_shape=(X_train_res.shape[1],)),
                BatchNormalization(),
                Dropout(dropout1),
                Dense(128, activation='relu'),
                BatchNormalization(),
                Dropout(dropout2),
                Dense(n_classes, activation='softmax')
            ])
            optimizer = Adam(learning_rate=lr)
            mlp_opt.compile(optimizer=optimizer, loss=focal_loss, metrics=['accuracy'])
            history = mlp_opt.fit(X_mlp_tr, y_mlp_tr, validation_data=(X_mlp_val, y_mlp_val), epochs=80, batch_size=128, callbacks=callbacks,
                                  verbose=0, class_weight=class_weight_for_keras)
            val_loss = min(history.history['val_loss'])
            return -val_loss
        study_mlp = optuna.create_study(direction='maximize')
        study_mlp.optimize(objective_mlp, n_trials=20)
        best_params_mlp = study_mlp.best_params
        mlp = Sequential([
            Dense(256, activation='relu', input_shape=(X_train_res.shape[1],)),
            BatchNormalization(),
            Dropout(best_params_mlp['dropout1']),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(best_params_mlp['dropout2']),
            Dense(n_classes, activation='softmax')
        ])
        optimizer = Adam(learning_rate=best_params_mlp['lr'])
        mlp.compile(optimizer=optimizer, loss=focal_loss, metrics=['accuracy'])
        mlp.fit(X_mlp_tr, y_mlp_tr, validation_data=(X_mlp_val, y_mlp_val), epochs=80, batch_size=128, callbacks=callbacks,
                verbose=0, class_weight=class_weight_for_keras)
        mlp.save(mlp_path)
    mlp_proba = mlp.predict(X_test_scaled, verbose=0)
    mlp_pred = np.argmax(mlp_proba, axis=1)
    mlp_metrics = {
        "Precision": precision_score(y_test, mlp_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, mlp_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, mlp_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, mlp_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, mlp_proba, multi_class='ovr') if mlp_proba.shape[1] > 1 else np.nan
    }
    logger.info("MLP metrics: %s", mlp_metrics)
    try:
        model_version = f"mlp_tabular_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'layers': [256, 128, n_classes], 'loss': 'focal_loss',
               'epochs': mlp.history.history['loss'][-1] if hasattr(mlp, 'history') else None}
        utils.log_model_version_sql(model_version, description="Keras MLP (tabular)",
                                    config={'params': cfg, 'metrics': mlp_metrics})
        logger.info("Logged MLP model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log MLP version: %s", e)
    logger.info("Attempting MLP calibration with CalibratedClassifierCV...")
    try:
        mlp_wrapper = KerasModelSklearnAdapter(build_fn=utils.build_mlp,
                                               input_dim=X_train_res.shape[1],
                                               n_classes=n_classes,
                                               lr=1e-3, epochs=30, batch_size=128, verbose=0,
                                               class_weight=class_weight_for_keras)
        adapter = KerasModelSklearnAdapter(keras_model=mlp,
                                           classes=getattr(mlp_wrapper, "classes_", np.arange(n_classes)))
        adapter.fit(X_mlp_tr, y_mlp_tr)
        calibrator = CalibratedClassifierCV(adapter, method='isotonic', cv='prefit')
        calibrator.fit(X_mlp_val, y_mlp_val)
        mlp_cal_proba = calibrator.predict_proba(X_test_scaled)
        logger.info("MLP calibration succeeded (isotonic).")
    except Exception as e:
        logger.warning("MLP calibration failed or skipped: %s. Falling back to raw probabilities / platt OVR.", e)
        def ovr_platt_calibrate(proba_val, y_val, proba_test):
            from sklearn.preprocessing import OneHotEncoder
            enc = OneHotEncoder(sparse_output=False)
            y_val_onehot = enc.fit_transform(y_val.reshape(-1, 1))
            calibrated = []
            for i in range(y_val_onehot.shape[1]):
                lr = LogisticRegression()
                lr.fit(proba_val[:, i].reshape(-1, 1), y_val_onehot[:, i])
                calibrated.append(lr.predict_proba(proba_test[:, i].reshape(-1, 1))[:, 1])
            return np.vstack(calibrated).T
        try:
            raw_proba_val = np.asarray(mlp.predict(X_mlp_val, verbose=0))
            raw_proba_test = np.asarray(mlp.predict(X_test_scaled, verbose=0))
            if raw_proba_val.ndim == 1:
                raw_proba_val = raw_proba_val.reshape(-1, 1)
                raw_proba_test = raw_proba_test.reshape(-1, 1)
            if raw_proba_val.shape[1] == 1 and n_classes == 2:
                raw_proba_val = np.vstack([1.0 - raw_proba_val.ravel(), raw_proba_val.ravel()]).T
                raw_proba_test = np.vstack([1.0 - raw_proba_test.ravel(), raw_proba_test.ravel()]).T
        except Exception as e2:
            logger.warning("Failed to get raw probabilities from Keras model: %s. Returning zeros.", e2)
            mlp_cal_proba = np.zeros((len(X_test_scaled), n_classes))
        else:
            try:
                if n_classes == 2:
                    pos_val = raw_proba_val[:, 1]
                    pos_test = raw_proba_test[:, 1]
                    lr = LogisticRegression(max_iter=2000, solver='lbfgs')
                    lr.fit(np.clip(pos_val.reshape(-1, 1), 1e-12, 1 - 1e-12), y_mlp_val)
                    calibrated_pos = lr.predict_proba(np.clip(pos_test.reshape(-1, 1), 1e-12, 1 - 1e-12))[:, 1]
                    mlp_cal_proba = np.vstack([1.0 - calibrated_pos, calibrated_pos]).T
                else:
                    mlp_cal_proba = ovr_platt_calibrate(raw_proba_val, y_mlp_val, raw_proba_test)
                logger.info("Applied fallback Platt/OVR calibration.")
            except Exception as e3:
                logger.warning("Fallback Platt/OVR calibration failed: %s. Using raw model probabilities.", e3)
                row_sums = raw_proba_test.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1.0
                mlp_cal_proba = raw_proba_test / row_sums
    mlp_cal_proba = np.asarray(mlp_cal_proba)
    if mlp_cal_proba.ndim == 1:
        mlp_cal_proba = mlp_cal_proba.reshape(-1, 1)
    if mlp_cal_proba.shape[1] < n_classes:
        pad = np.zeros((mlp_cal_proba.shape[0], n_classes - mlp_cal_proba.shape[1]))
        mlp_cal_proba = np.hstack([mlp_cal_proba, pad])
    elif mlp_cal_proba.shape[1] > n_classes:
        mlp_cal_proba = mlp_cal_proba[:, :n_classes]
    row_sums = mlp_cal_proba.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    mlp_cal_proba = mlp_cal_proba / row_sums
    train_counts = Counter(y_train_res)
    rare_classes = [cid for cid, count in train_counts.items() if count < 500]
    for cid in rare_classes:
        X_rare = X_train_res[y_train_res == cid]
        if len(X_rare) > 0:
            class DRCGAN(nn.Module):
                def __init__(self, input_dim, noise_dim=100):
                    super().__init__()
                    self.generator = nn.Sequential(nn.Linear(noise_dim, 128), nn.ReLU(), nn.Linear(128, input_dim))
                    self.discriminator = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, 1),
                                                       nn.Sigmoid())
            gan = DRCGAN(input_dim=X_rare.shape[1])
            generator_optimizer = optim.Adam(gan.generator.parameters(), lr=0.0002)
            discriminator_optimizer = optim.Adam(gan.discriminator.parameters(), lr=0.0002)
            criterion = nn.BCELoss()
            X_rare_tensor = torch.tensor(X_rare, dtype=torch.float32)
            for epoch in range(10):
                for i in range(0, len(X_rare), 64):
                    real = X_rare_tensor[i:i + 64]
                    batch_size = real.size(0)
                    discriminator_optimizer.zero_grad()
                    real_labels = torch.ones(batch_size, 1)
                    fake_noise = torch.randn(batch_size, 100)
                    fake = gan.generator(fake_noise)
                    fake_labels = torch.zeros(batch_size, 1)
                    d_real = gan.discriminator(real)
                    d_fake = gan.discriminator(fake.detach())
                    d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)
                    d_loss.backward()
                    discriminator_optimizer.step()
                    generator_optimizer.zero_grad()
                    g_fake = gan.discriminator(fake)
                    g_loss = criterion(g_fake, real_labels)
                    g_loss.backward()
                    generator_optimizer.step()
                logger.info(
                    f"GAN for class {cid} epoch {epoch}: D_loss={d_loss.item():.4f}, G_loss={g_loss.item():.4f}")
            noise = torch.randn(1000, 100)
            synth = gan.generator(noise).detach().numpy()
            X_train_res = np.vstack([X_train_res, synth])
            y_train_res = np.hstack([y_train_res, np.full(1000, cid)])
            classes_res = np.unique(y_train_res)
            class_weights_res = compute_class_weight('balanced', classes=classes_res, y=y_train_res)
            class_weight_map_res = {c: w for c, w in zip(classes_res, class_weights_res)}
            sample_weight_res = np.array([class_weight_map_res[c] for c in y_train_res])
    logger.info("Applied GAN augmentation for rare classes: new train size %d", len(y_train_res))
    try:
        classes_arr = np.unique(y_train_res)
        cw = compute_class_weight(class_weight='balanced', classes=classes_arr, y=y_train_res)
        class_weight_for_keras = {int(c): float(w) for c, w in zip(classes_arr, cw)}
        logger.info("Updated class_weight_for_keras after GAN: %s", class_weight_for_keras)
    except Exception as e:
        logger.warning("Failed to update class weights after GAN: %s", e)
    if isinstance(class_weight_for_keras, dict):
        max_w = 100.0
        for k in list(class_weight_for_keras.keys()):
            if class_weight_for_keras[k] > max_w:
                logger.info("Clipping class weight for %s from %s to %s", k, class_weight_for_keras[k], max_w)
                class_weight_for_keras[k] = max_w
    binary_targets = ['webddos', 'portmap']
    binary_models = {}
    binary_thresholds = {}
    for cname in binary_targets:
        binary_path = os.path.join(output_dir, f"binary_xgb_{cname}.pkl")
        if os.path.exists(binary_path):
            logger.info("Binary model for %s already trained. Loading %s...", cname, binary_path)
            with open(binary_path, "rb") as f:
                bin_data = pickle.load(f)
                binary_models[cname] = bin_data['model']
                binary_thresholds[cname] = bin_data['threshold']
        else:
            if cname not in label_encoder.classes_:
                logger.info("Class %s not in label encoder, skipping binary/OVR", cname)
                continue
            cid = int(np.where(label_encoder.classes_ == cname)[0][0])
            y_train_bin = (y_train_res == cid).astype(int)
            n_pos = int(y_train_bin.sum())
            logger.info("Preparing binary dataset for %s: pos=%d total=%d", cname, n_pos, len(y_train_bin))
            if n_pos == 0:
                logger.warning("No positive examples for %s in train - skipping binary training", cname)
                continue
            try:
                if n_pos < 30:
                    logger.info("Small class (%s). Using oversampling.", cname)
                    ros = RandomOverSampler(sampling_strategy={1: max(50, n_pos * 5)}, random_state=rng)
                    X_bin, y_bin = ros.fit_resample(X_train_res, y_train_bin)
                    neg_target = int((y_bin == 0).sum())
                else:
                    neg_idx = np.where(y_train_bin == 0)[0]
                    pos_idx = np.where(y_train_bin == 1)[0]
                    neg_target = min(len(neg_idx), max(1, int(n_pos * undersample_ratio)))
                    rng_local = np.random.RandomState(rng)
                    chosen_neg = rng_local.choice(neg_idx, size=neg_target, replace=False)
                    keep_idx = np.concatenate([pos_idx, chosen_neg])
                    X_bin = X_train_res[keep_idx]
                    y_bin = y_train_bin[keep_idx]
                scale_pos = float((y_bin == 0).sum()) / max(1, int((y_bin == 1).sum()))
                Xb_tr, Xb_val, yb_tr, yb_val = train_test_split(X_bin, y_bin, test_size=0.2, stratify=y_bin,
                                                                random_state=rng)
                xgb_bin = XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=6,
                                        subsample=0.9, colsample_bytree=0.8,
                                        random_state=rng, n_jobs=-1, eval_metric='aucpr',
                                        objective='binary:logistic',
                                        scale_pos_weight=scale_pos, use_label_encoder=False)
                logger.info("Training binary XGB for %s (scale_pos_weight=%.2f)...", cname, scale_pos)
                xgb_bin.fit(Xb_tr, yb_tr, eval_set=[(Xb_val, yb_val)], verbose=False)
                thr = 0.5
                try:
                    thr_candidate = utils.get_oof_thresholds_binary(XGBClassifier, X_train_res, y_train_bin,
                                                                    model_params={'n_estimators': 300,
                                                                                  'learning_rate': 0.03, 'max_depth': 6,
                                                                                  'random_state': rng, 'n_jobs': -1,
                                                                                  'subsample': 0.9, 'colsample_bytree': 0.8,
                                                                                  'scale_pos_weight': scale_pos,
                                                                                  'objective': 'binary:logistic',
                                                                                  'use_label_encoder': False},
                                                                    n_splits=5, desired_precision=binary_desired_precision,
                                                                    rank_k=top_k_fallback)
                    if thr_candidate is not None:
                        thr = float(thr_candidate)
                except TypeError as te:
                    logger.warning(
                        "utils.get_oof_thresholds_binary signature mismatch: %s. Falling back to val PR computation.", te)
                except Exception as ee:
                    logger.warning("utils.get_oof_thresholds_binary failed: %s. Falling back to val PR computation.", ee)
                try:
                    val_proba = xgb_bin.predict_proba(Xb_val)[:, 1]
                    p, r, thr_candidate = precision_recall_curve(yb_val, val_proba)
                    idx = np.where(p >= binary_desired_precision)[0]
                    if len(idx) > 0 and idx[0] < len(thr_candidate):
                        thr = float(thr_candidate[idx[0]])
                    else:
                        f1s = 2 * p * r / (p + r + 1e-12)
                        best = int(np.nanargmax(f1s))
                        if best < len(thr_candidate):
                            thr = float(thr_candidate[best])
                except Exception:
                    pass
                binary_models[cname] = xgb_bin
                binary_thresholds[cname] = float(thr)
                logger.info("Trained binary XGB for %s, chosen_thr=%.6f, pos=%d, undersampled_neg=%d", cname, thr, n_pos,
                            int(neg_target))
                with open(binary_path, "wb") as f:
                    pickle.dump({'model': xgb_bin, 'threshold': thr, 'scale_pos_weight': float(scale_pos),
                                 'pos_in_train': int(n_pos), 'undersampled_negatives': int(neg_target)}, f)
                oof_full = None
                try:
                    oof_full = utils.get_oof_proba_binary(XGBClassifier, X_train_res, y_train_bin,
                                                          model_params={'n_estimators': 300, 'learning_rate': 0.03,
                                                                        'max_depth': 6, 'random_state': rng, 'n_jobs': -1,
                                                                        'subsample': 0.9, 'colsample_bytree': 0.8,
                                                                        'scale_pos_weight': scale_pos,
                                                                        'objective': 'binary:logistic',
                                                                        'use_label_encoder': False},
                                                          n_splits=5)
                except Exception as ee:
                    logger.warning("utils.get_oof_proba_binary failed or signature mismatch: %s", ee)
                if oof_full is not None:
                    np.save(os.path.join(output_dir, f"oof_proba_{cname}.npy"), oof_full)
                    logger.info("Saved OOF proba for %s", cname)
            except Exception as e:
                logger.exception("Binary training for %s failed: %s", cname, e)
    iso_path = os.path.join(output_dir, "isolation_forest_benign.pkl")
    ae_path = os.path.join(output_dir, "autoencoder_benign.keras")
    if 'benign' in label_encoder.classes_:
        benign_idx = int(np.where(label_encoder.classes_ == 'benign')[0][0])
        X_train_benign = X_train_res[y_train_res == benign_idx]
        if len(X_train_benign) < 50:
            logger.warning("Too few benign examples (%d) to reliably train anomaly detectors", len(X_train_benign))
        else:
            if os.path.exists(iso_path):
                logger.info("IsolationForest already trained. Loading %s...", iso_path)
                with open(iso_path, "rb") as f:
                    iso = pickle.load(f)
            else:
                try:
                    X_hold_tr, X_hold_val, y_hold_tr, y_hold_val = train_test_split(X_train_res, y_train_res,
                                                                                    test_size=0.15, stratify=y_train_res,
                                                                                    random_state=rng)
                    y_hold_attack = (y_hold_val != benign_idx).astype(int)
                    if int(y_hold_attack.sum()) == 0:
                        logger.warning(
                            "No attacks in holdout for anomaly tuning; training IsolationForest with default contamination=0.01")
                        iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=rng, n_jobs=-1)
                        iso.fit(X_train_benign)
                    else:
                        best_f1 = -1.0
                        best_cont = 0.01
                        for cont in [0.001, 0.0025, 0.005, 0.01, 0.02]:
                            iso_tmp = IsolationForest(n_estimators=200, contamination=cont, random_state=rng, n_jobs=-1)
                            iso_tmp.fit(X_train_benign)
                            pred_anomaly = (iso_tmp.predict(X_hold_val) == -1).astype(int)
                            f1 = f1_score(y_hold_attack, pred_anomaly, zero_division=0)
                            logger.info("Isolation cont=%s F1_hold=%s", cont, f1)
                            if f1 > best_f1:
                                best_f1 = f1
                                best_cont = cont
                        iso = IsolationForest(n_estimators=200, contamination=best_cont, random_state=rng, n_jobs=-1)
                        iso.fit(X_train_benign)
                        logger.info("IsolationForest chosen cont=%s bestF1=%s", best_cont, best_f1)
                    with open(iso_path, "wb") as f:
                        pickle.dump(iso, f)
                except Exception as e:
                    logger.exception("IsolationForest tuning/fit failed: %s", e)
            if os.path.exists(ae_path):
                logger.info("Autoencoder already trained. Loading %s...", ae_path)
                ae = load_model(ae_path)
            else:
                try:
                    benign_mask = (y_train_res == benign_idx)
                    X_ben = X_train_res[benign_mask]
                    if len(X_ben) < 50:
                        logger.warning("Too few benign examples (%d) for Autoencoder", len(X_ben))
                    else:
                        tr_Xb, val_Xb = train_test_split(X_ben, test_size=0.2, random_state=rng)
                        inp_dim = X_train_res.shape[1]
                        inp = Input(shape=(inp_dim,))
                        x = Dense(128, activation='relu')(inp)
                        x = Dense(32, activation='relu')(x)
                        x = Dense(128, activation='relu')(x)
                        out = Dense(inp_dim, activation='linear')(x)
                        ae = Model(inp, out)
                        ae.compile(optimizer='adam', loss='mse')
                        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
                        ae.fit(tr_Xb, tr_Xb, validation_data=(val_Xb, val_Xb), epochs=100, batch_size=256, callbacks=[es],
                               verbose=0)
                        ae.save(ae_path)
                except Exception as e:
                    logger.exception("Autoencoder train failed: %s", e)
    else:
        logger.warning("No 'benign' class present — skipping anomaly detectors")
    logger.info("Finding per-class thresholds on TRAIN via CV (safe)...")
    def find_thresholds_cv_safe_wrap(model, X, y, cv=5, desired_precision=0.85):
        try:
            skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=rng)
            thresholds = {}
            for cid in np.unique(y):
                y_bin = (y == cid).astype(int)
                oof_proba = []
                for tr_idx, val_idx in skf.split(X, y_bin):
                    model_clone = clone(model)
                    model_clone.fit(X[tr_idx], y_bin[tr_idx])
                    oof_proba.append(model_clone.predict_proba(X[val_idx])[:, 1])
                oof_proba = np.concatenate(oof_proba)
                p, r, thr_cand = precision_recall_curve(y_bin, oof_proba)
                f1s = 2 * p * r / (p + r + 1e-12)
                best_idx = np.nanargmax(f1s)
                thresholds[cid] = thr_cand[best_idx] if best_idx < len(thr_cand) else 0.5
            return thresholds
        except TypeError as te:
            logger.warning("utils.find_thresholds_cv_safe signature mismatch: %s", te)
        except Exception as e:
            logger.warning("utils.find_thresholds_cv_safe failed: %s", e)
        logger.info("Falling back to default per-class thresholds = 0.5")
        return {i: 0.5 for i in range(n_classes)}
    try:
        xgb_for_thresh = clone(xgb)
        xgb_for_thresh.fit(X_train_res, y_train_res,
                           sample_weight=sample_weight_res)
        per_class_thresholds = find_thresholds_cv_safe_wrap(xgb_for_thresh, X_train_res, y_train_res, cv=5,
                                                            desired_precision=0.85)
        logger.info("Per-class thresholds (from CV) computed")
    except Exception as e:
        logger.exception("Threshold CV failed: %s", e)
        per_class_thresholds = {i: 0.5 for i in range(n_classes)}
    if os.path.exists(top_feature_idxs_path):
        logger.info("Top feature idxs already computed. Loading %s...", top_feature_idxs_path)
        with open(top_feature_idxs_path, "rb") as f:
            idxs = pickle.load(f)
    else:
        try:
            xgb_for_shap = clone(xgb)
            xgb_for_shap.fit(X_train_res, y_train_res, sample_weight=sample_weight_res)
            import shap
            booster = xgb_for_shap.get_booster()
            booster.feature_names = feature_names
            explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")
            sample_size = min(1000, len(X_train_res))
            rng_local = np.random.RandomState(rng)
            sample_idx = rng_local.choice(len(X_train_res), size=sample_size, replace=False)
            X_sample = X_train_res[sample_idx]
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                class_means = [np.abs(sv).mean(axis=0) for sv in shap_values]
                mean_abs = np.mean(np.array(class_means), axis=0)
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                abs_mean_samples = np.abs(shap_values).mean(axis=0)
                mean_abs = np.mean(abs_mean_samples, axis=1)
            else:
                mean_abs = np.abs(shap_values).mean(axis=0)
            shap_df = pd.DataFrame({'mean_abs_shap': mean_abs}, index=feature_names)
            important_feats = shap_df.sort_values('mean_abs_shap', ascending=False)
            logger.info("Top features (SHAP TreeExplainer, aggregated over %d samples): %s", sample_size,
                        list(important_feats.head(10).index))
        except Exception as e_shap:
            logger.warning(f"Fast SHAP path failed or skipped: {e_shap}. Using sampled permutation importance fallback.")
            try:
                perm_sample = min(1000, len(X_val))
                idx = np.random.RandomState(rng).choice(len(X_val), size=perm_sample, replace=False)
                X_perm = X_val[idx]
                y_perm = y_val[idx]
                res = permutation_importance(xgb, X_perm, y_perm,
                                             n_repeats=100,
                                             scoring='average_precision',
                                             n_jobs=2,
                                             random_state=rng)
                perm_df = pd.DataFrame({'importance_mean': res.importances_mean}, index=feature_names)
                important_feats = perm_df.sort_values('importance_mean', ascending=False)
                logger.info("Top features (permutation sampled): %s", list(important_feats.head(10).index))
            except Exception as e_perm:
                logger.exception(f"Permutation importance fallback failed: {e_perm}")
                important_feats = pd.DataFrame({'score': [0] * len(feature_names)}, index=feature_names)
        colname = important_feats.columns[0]
        k_keep = 40
        feats_sorted = important_feats.sort_values(colname, ascending=False).index.tolist()
        if len(feats_sorted) > k_keep:
            kept_features = feats_sorted[:k_keep]
        else:
            kept_features = feats_sorted
        logger.info("Keeping %d features after importance filter (top-%d)", len(kept_features), k_keep)
        idxs = [feature_names.index(f) for f in kept_features if f in feature_names]
        if len(idxs) == 0:
            logger.warning("No kept features found in feature_names; falling back to all numeric features")
            idxs = list(range(len(feature_names)))
        with open(top_feature_idxs_path, "wb") as f:
            pickle.dump(idxs, f)
        logger.info("Saved top feature idxs to %s", top_feature_idxs_path)
    X_train_shap = X_train_res[:, idxs]
    X_test_shap = X_test_scaled[:, idxs]
    X_tr_sub_shap, X_val_shap, y_tr_sub, y_val = train_test_split(X_train_shap, y_train_res, test_size=0.15, stratify=y_train_res,
                                                        random_state=rng)
    sw_tr = np.array([class_weight_map_res.get(c, 1.0) for c in y_tr_sub]) if 'class_weight_map_res' in locals() else None
    if os.path.exists(xgb_final_path):
        logger.info("XGB final already trained. Loading %s...", xgb_final_path)
        with open(xgb_final_path, "rb") as f:
            xgb_final = pickle.load(f)
    else:
        logger.info("Training XGBoost final (filtered)...")
        xgb_final = clone(xgb)
        xgb_final.fit(X_tr_sub_shap, y_tr_sub, sample_weight=sw_tr, eval_set=[(X_val_shap, y_val)], verbose=False)
        with open(xgb_final_path, "wb") as f:
            pickle.dump(xgb_final, f)
    xgb_final_proba = xgb_final.predict_proba(X_test_shap)
    xgb_final_pred = np.argmax(xgb_final_proba, axis=1)
    if xgb_final_proba.shape[1] != y_test_bin.shape[1]:
        try:
            y_test_bin = label_binarize(y_test, classes=np.arange(xgb_final_proba.shape[1]))
        except Exception:
            pass
    xgb_final_metrics = {
        "Precision": precision_score(y_test, xgb_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, xgb_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, xgb_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, xgb_final_proba,
                                          average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, xgb_final_proba, multi_class='ovr') if xgb_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("XGB final (filtered) metrics: %s", xgb_final_metrics)
    try:
        model_version = f"xgb_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': xgb_final.get_params().get('n_estimators', None), 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="XGB final (top-k features)",
                                    config={'params': cfg, 'metrics': xgb_final_metrics})
        logger.info("Logged XGB final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log XGB final version: %s", e)
    if os.path.exists(rf_final_path):
        logger.info("RF final already trained. Loading %s...", rf_final_path)
        with open(rf_final_path, "rb") as f:
            rf_final = pickle.load(f)
    else:
        logger.info("Training RF final (filtered)...")
        rf_final = clone(rf)
        rf_final.fit(X_train_shap, y_train_res)
        with open(rf_final_path, "wb") as f:
            pickle.dump(rf_final, f)
    rf_final_pred = rf_final.predict(X_test_shap)
    rf_final_proba = rf_final.predict_proba(X_test_shap)
    rf_final_metrics = {
        "Precision": precision_score(y_test, rf_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, rf_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, rf_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, rf_final_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, rf_final_proba, multi_class='ovr') if rf_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("RF final (filtered) metrics: %s", rf_final_metrics)
    try:
        model_version = f"rf_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'model': 'BalancedRandomForest', 'n_estimators': rf_final.get_params().get('n_estimators', None),
               'max_depth': rf_final.get_params().get('max_depth', None), 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="BalancedRandomForest final (top-k features)",
                                    config={'params': cfg, 'metrics': rf_final_metrics})
        logger.info("Logged RF final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log RF final version: %s", e)
    if len(X_train_shap) > 1000:
        X_mlp_tr_final, X_mlp_val_final, y_mlp_tr_final, y_mlp_val_final = train_test_split(X_train_shap, y_train_res, test_size=0.15,
                                                                                            stratify=y_train_res, random_state=rng)
    else:
        X_mlp_tr_final, X_mlp_val_final, y_mlp_tr_final, y_mlp_val_final = X_train_shap, X_train_shap[:1], y_train_res, y_train_res[:1]
    if os.path.exists(mlp_final_path):
        logger.info("MLP final already trained. Loading %s...", mlp_final_path)
        mlp_final = load_model(mlp_final_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
    else:
        logger.info("Training MLP final (filtered)...")
        mlp_final = Sequential([
            Dense(256, activation='relu', input_shape=(len(idxs),)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            Dense(n_classes, activation='softmax')
        ])
        mlp_final.compile(optimizer=Adam(learning_rate=1e-3),
                          loss=focal_loss,
                          metrics=['accuracy'])
        mlp_final.fit(X_mlp_tr_final, y_mlp_tr_final, validation_data=(X_mlp_val_final, y_mlp_val_final), epochs=80, batch_size=128, callbacks=callbacks,
                      verbose=0, class_weight=class_weight_for_keras)
        mlp_final.save(mlp_final_path)
    mlp_final_proba = mlp_final.predict(X_test_shap, verbose=0)
    mlp_final_pred = np.argmax(mlp_final_proba, axis=1)
    mlp_final_metrics = {
        "Precision": precision_score(y_test, mlp_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, mlp_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, mlp_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, mlp_final_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, mlp_final_proba, multi_class='ovr') if mlp_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("MLP final (filtered) metrics: %s", mlp_final_metrics)
    try:
        model_version = f"mlp_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'layers': [256, 128, n_classes], 'loss': 'focal_loss',
               'epochs': mlp_final.history.history['loss'][-1] if hasattr(mlp_final, 'history') else None, 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="Keras MLP final (top-k features)",
                                    config={'params': cfg, 'metrics': mlp_final_metrics})
        logger.info("Logged MLP final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log MLP final version: %s", e)
    logger.info("Attempting MLP final calibration with CalibratedClassifierCV...")
    try:
        mlp_final_wrapper = KerasModelSklearnAdapter(build_fn=utils.build_mlp,
                                                     input_dim=len(idxs),
                                                     n_classes=n_classes,
                                                     lr=1e-3, epochs=30, batch_size=128, verbose=0,
                                                     class_weight=class_weight_for_keras)
        adapter_final = KerasModelSklearnAdapter(keras_model=mlp_final,
                                                 classes=getattr(mlp_final_wrapper, "classes_", np.arange(n_classes)))
        adapter_final.fit(X_mlp_tr_final, y_mlp_tr_final)
        calibrator_final = CalibratedClassifierCV(adapter_final, method='isotonic', cv='prefit')
        calibrator_final.fit(X_mlp_val_final, y_mlp_val_final)
        mlp_final_cal_proba = calibrator_final.predict_proba(X_test_shap)
        logger.info("MLP final calibration succeeded (isotonic).")
    except Exception as e:
        logger.warning("MLP final calibration failed or skipped: %s. Falling back to raw probabilities / platt OVR.", e)
        try:
            raw_proba_val_final = np.asarray(mlp_final.predict(X_mlp_val_final, verbose=0))
            raw_proba_test_shap = np.asarray(mlp_final.predict(X_test_shap, verbose=0))
            if raw_proba_val_final.ndim == 1:
                raw_proba_val_final = raw_proba_val_final.reshape(-1, 1)
                raw_proba_test_shap = raw_proba_test_shap.reshape(-1, 1)
            if raw_proba_val_final.shape[1] == 1 and n_classes == 2:
                raw_proba_val_final = np.vstack([1.0 - raw_proba_val_final.ravel(), raw_proba_val_final.ravel()]).T
                raw_proba_test_shap = np.vstack([1.0 - raw_proba_test_shap.ravel(), raw_proba_test_shap.ravel()]).T
        except Exception as e2:
            logger.warning("Failed to get raw probabilities from MLP final: %s. Returning zeros.", e2)
            mlp_final_cal_proba = np.zeros((len(X_test_shap), n_classes))
        else:
            try:
                if n_classes == 2:
                    pos_val = raw_proba_val_final[:, 1]
                    pos_test = raw_proba_test_shap[:, 1]
                    lr = LogisticRegression(max_iter=2000, solver='lbfgs')
                    lr.fit(np.clip(pos_val.reshape(-1, 1), 1e-12, 1 - 1e-12), y_mlp_val_final)
                    calibrated_pos = lr.predict_proba(np.clip(pos_test.reshape(-1, 1), 1e-12, 1 - 1e-12))[:, 1]
                    mlp_final_cal_proba = np.vstack([1.0 - calibrated_pos, calibrated_pos]).T
                else:
                    mlp_final_cal_proba = ovr_platt_calibrate(raw_proba_val_final, y_mlp_val_final, raw_proba_test_shap)
                logger.info("Applied fallback Platt/OVR calibration for MLP final.")
            except Exception as e3:
                logger.warning("Fallback Platt/OVR calibration for MLP final failed: %s. Using raw model probabilities.", e3)
                row_sums = raw_proba_test_shap.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1.0
                mlp_final_cal_proba = raw_proba_test_shap / row_sums
    mlp_final_cal_proba = np.asarray(mlp_final_cal_proba)
    if mlp_final_cal_proba.ndim == 1:
        mlp_final_cal_proba = mlp_final_cal_proba.reshape(-1, 1)
    if mlp_final_cal_proba.shape[1] < n_classes:
        pad = np.zeros((mlp_final_cal_proba.shape[0], n_classes - mlp_final_cal_proba.shape[1]))
        mlp_final_cal_proba = np.hstack([mlp_final_cal_proba, pad])
    elif mlp_final_cal_proba.shape[1] > n_classes:
        mlp_final_cal_proba = mlp_final_cal_proba[:, :n_classes]
    row_sums = mlp_final_cal_proba.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    mlp_final_cal_proba = mlp_final_cal_proba / row_sums
    if os.path.exists(svm_path):
        logger.info("SVM already trained. Loading %s...", svm_path)
        with open(svm_path, "rb") as f:
            svm = pickle.load(f)
    else:
        logger.info("Training SVM...")
        svm = SVC(probability=True, random_state=rng, class_weight='balanced')
        svm.fit(X_train_res, y_train_res)
        with open(svm_path, "wb") as f:
            pickle.dump(svm, f)
    svm_pred = svm.predict(X_test_scaled)
    svm_proba = svm.predict_proba(X_test_scaled)
    svm_metrics = {
        "Precision": precision_score(y_test, svm_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, svm_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, svm_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, svm_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, svm_proba, multi_class='ovr') if svm_proba.shape[1] > 1 else np.nan
    }
    logger.info("SVM metrics: %s", svm_metrics)
    try:
        model_version = f"svm_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'kernel': svm.get_params().get('kernel', None)}
        utils.log_model_version_sql(model_version, description="SVM base model",
                                    config={'params': cfg, 'metrics': svm_metrics})
        logger.info("Logged SVM model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log SVM version: %s", e)
    if os.path.exists(logreg_path):
        logger.info("Logistic Regression already trained. Loading %s...", logreg_path)
        with open(logreg_path, "rb") as f:
            logreg = pickle.load(f)
    else:
        logger.info("Training Logistic Regression...")
        logreg = LogisticRegression(max_iter=2000, multi_class='multinomial', class_weight='balanced', random_state=rng)
        logreg.fit(X_train_res, y_train_res)
        with open(logreg_path, "wb") as f:
            pickle.dump(logreg, f)
    logreg_pred = logreg.predict(X_test_scaled)
    logreg_proba = logreg.predict_proba(X_test_scaled)
    logreg_metrics = {
        "Precision": precision_score(y_test, logreg_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, logreg_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, logreg_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, logreg_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, logreg_proba, multi_class='ovr') if logreg_proba.shape[1] > 1 else np.nan
    }
    logger.info("Logistic Regression metrics: %s", logreg_metrics)
    try:
        model_version = f"logreg_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'max_iter': logreg.get_params().get('max_iter', None)}
        utils.log_model_version_sql(model_version, description="Logistic Regression base model",
                                    config={'params': cfg, 'metrics': logreg_metrics})
        logger.info("Logged Logistic Regression model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log Logistic Regression version: %s", e)
    if os.path.exists(nb_path):
        logger.info("Naive Bayes already trained. Loading %s...", nb_path)
        with open(nb_path, "rb") as f:
            nb = pickle.load(f)
    else:
        logger.info("Optimizing and training Naive Bayes with Optuna...")
        def objective_nb(trial):
            var_smoothing = trial.suggest_float('var_smoothing', 1e-12, 1e-1, log=True)
            nb_opt = GaussianNB(var_smoothing=var_smoothing)
            score = cross_val_score(nb_opt, X_train_res, y_train_res, cv=3, scoring='f1_macro').mean()
            return score
        study_nb = optuna.create_study(direction='maximize')
        study_nb.optimize(objective_nb, n_trials=20)
        best_params_nb = study_nb.best_params
        nb = GaussianNB(**best_params_nb)
        nb.fit(X_train_res, y_train_res)
        with open(nb_path, "wb") as f:
            pickle.dump(nb, f)
    nb_pred = nb.predict(X_test_scaled)
    nb_proba = nb.predict_proba(X_test_scaled)
    nb_metrics = {
        "Precision": precision_score(y_test, nb_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, nb_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, nb_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, nb_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, nb_proba, multi_class='ovr') if nb_proba.shape[1] > 1 else np.nan
    }
    logger.info("Naive Bayes metrics: %s", nb_metrics)
    try:
        model_version = f"nb_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {}
        utils.log_model_version_sql(model_version, description="Naive Bayes base model",
                                    config={'params': cfg, 'metrics': nb_metrics})
        logger.info("Logged Naive Bayes model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log Naive Bayes version: %s", e)
    if os.path.exists(dt_path):
        logger.info("Decision Tree already trained. Loading %s...", dt_path)
        with open(dt_path, "rb") as f:
            dt = pickle.load(f)
    else:
        logger.info("Training Decision Tree...")
        dt = DecisionTreeClassifier(random_state=rng, class_weight='balanced')
        dt.fit(X_train_res, y_train_res)
        with open(dt_path, "wb") as f:
            pickle.dump(dt, f)
    dt_pred = dt.predict(X_test_scaled)
    dt_proba = dt.predict_proba(X_test_scaled)
    dt_metrics = {
        "Precision": precision_score(y_test, dt_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, dt_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, dt_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, dt_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, dt_proba, multi_class='ovr') if dt_proba.shape[1] > 1 else np.nan
    }
    logger.info("Decision Tree metrics: %s", dt_metrics)
    try:
        model_version = f"dt_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'max_depth': dt.get_params().get('max_depth', None)}
        utils.log_model_version_sql(model_version, description="Decision Tree base model",
                                    config={'params': cfg, 'metrics': dt_metrics})
        logger.info("Logged Decision Tree model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log Decision Tree version: %s", e)
    if os.path.exists(dt_final_path):
        logger.info("Decision Tree final already trained. Loading %s...", dt_final_path)
        with open(dt_final_path, "rb") as f:
            dt_final = pickle.load(f)
    else:
        logger.info("Training Decision Tree final (filtered)...")
        dt_final = clone(dt)
        dt_final.fit(X_train_shap, y_train_res)
        with open(dt_final_path, "wb") as f:
            pickle.dump(dt_final, f)
    dt_final_pred = dt_final.predict(X_test_shap)
    dt_final_proba = dt_final.predict_proba(X_test_shap)
    dt_final_metrics = {
        "Precision": precision_score(y_test, dt_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, dt_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, dt_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, dt_final_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, dt_final_proba, multi_class='ovr') if dt_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("Decision Tree final metrics: %s", dt_final_metrics)
    try:
        model_version = f"dt_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'max_depth': dt_final.get_params().get('max_depth', None), 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="Decision Tree final (top-k features)",
                                    config={'params': cfg, 'metrics': dt_final_metrics})
        logger.info("Logged Decision Tree final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log Decision Tree final version: %s", e)
    if os.path.exists(knn_path):
        logger.info("KNN already trained. Loading %s...", knn_path)
        with open(knn_path, "rb") as f:
            knn = pickle.load(f)
    else:
        logger.info("Training KNN...")
        knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        knn.fit(X_train_res, y_train_res)
        with open(knn_path, "wb") as f:
            pickle.dump(knn, f)
    knn_pred = knn.predict(X_test_scaled)
    knn_proba = knn.predict_proba(X_test_scaled)
    knn_metrics = {
        "Precision": precision_score(y_test, knn_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, knn_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, knn_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, knn_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, knn_proba, multi_class='ovr') if knn_proba.shape[1] > 1 else np.nan
    }
    logger.info("KNN metrics: %s", knn_metrics)
    try:
        model_version = f"knn_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_neighbors': knn.get_params().get('n_neighbors', None)}
        utils.log_model_version_sql(model_version, description="KNN base model",
                                    config={'params': cfg, 'metrics': knn_metrics})
        logger.info("Logged KNN model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log KNN version: %s", e)
    if os.path.exists(catboost_path):
        logger.info("CatBoost already trained. Loading %s...", catboost_path)
        with open(catboost_path, "rb") as f:
            catboost = pickle.load(f)
    else:
        logger.info("Training CatBoost...")
        catboost = CatBoostClassifier(n_estimators=800, learning_rate=0.03, max_depth=8, random_state=rng, verbose=0, class_weights=cw)
        catboost.fit(X_train_res, y_train_res)
        with open(catboost_path, "wb") as f:
            pickle.dump(catboost, f)
    catboost_pred = catboost.predict(X_test_scaled)
    catboost_proba = catboost.predict_proba(X_test_scaled)
    catboost_metrics = {
        "Precision": precision_score(y_test, catboost_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, catboost_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, catboost_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, catboost_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, catboost_proba, multi_class='ovr') if catboost_proba.shape[1] > 1 else np.nan
    }
    logger.info("CatBoost metrics: %s", catboost_metrics)
    try:
        model_version = f"catboost_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': catboost.get_params().get('n_estimators', None)}
        utils.log_model_version_sql(model_version, description="CatBoost base model",
                                    config={'params': cfg, 'metrics': catboost_metrics})
        logger.info("Logged CatBoost model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log CatBoost version: %s", e)
    if os.path.exists(catboost_final_path):
        logger.info("CatBoost final already trained. Loading %s...", catboost_final_path)
        with open(catboost_final_path, "rb") as f:
            catboost_final = pickle.load(f)
    else:
        logger.info("Training CatBoost final (filtered)...")
        catboost_final = clone(catboost)
        catboost_final.fit(X_train_shap, y_train_res)
        with open(catboost_final_path, "wb") as f:
            pickle.dump(catboost_final, f)
    catboost_final_pred = catboost_final.predict(X_test_shap)
    catboost_final_proba = catboost_final.predict_proba(X_test_shap)
    catboost_final_metrics = {
        "Precision": precision_score(y_test, catboost_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, catboost_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, catboost_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, catboost_final_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, catboost_final_proba, multi_class='ovr') if catboost_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("CatBoost final metrics: %s", catboost_final_metrics)
    try:
        model_version = f"catboost_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': catboost_final.get_params().get('n_estimators', None), 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="CatBoost final (top-k features)",
                                    config={'params': cfg, 'metrics': catboost_final_metrics})
        logger.info("Logged CatBoost final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log CatBoost final version: %s", e)
    if os.path.exists(adaboost_path):
        logger.info("AdaBoost already trained. Loading %s...", adaboost_path)
        with open(adaboost_path, "rb") as f:
            adaboost = pickle.load(f)
    else:
        logger.info("Optimizing and training AdaBoost with Optuna...")
        def objective_adaboost(trial):
            n_estimators = trial.suggest_int('n_estimators', 50, 200)
            learning_rate = trial.suggest_float('learning_rate', 0.01, 1.0)
            base_depth = trial.suggest_int('base_depth', 1, 3)
            base_dt = DecisionTreeClassifier(max_depth=base_depth, class_weight='balanced')
            adaboost_opt = AdaBoostClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=rng)
            score = cross_val_score(adaboost_opt, X_train_res, y_train_res, cv=3, scoring='f1_macro').mean()
            return score
        study_adaboost = optuna.create_study(direction='maximize')
        study_adaboost.optimize(objective_adaboost, n_trials=20)
        best_params_adaboost = study_adaboost.best_params
        base_dt = DecisionTreeClassifier(max_depth=best_params_adaboost['base_depth'], class_weight='balanced')
        adaboost = AdaBoostClassifier(n_estimators=best_params_adaboost['n_estimators'], learning_rate=best_params_adaboost['learning_rate'], random_state=rng)
        adaboost.fit(X_train_res, y_train_res)
        with open(adaboost_path, "wb") as f:
            pickle.dump(adaboost, f)
    adaboost_pred = adaboost.predict(X_test_scaled)
    adaboost_proba = adaboost.predict_proba(X_test_scaled)
    adaboost_metrics = {
        "Precision": precision_score(y_test, adaboost_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, adaboost_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, adaboost_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, adaboost_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, adaboost_proba, multi_class='ovr') if adaboost_proba.shape[1] > 1 else np.nan
    }
    logger.info("AdaBoost metrics: %s", adaboost_metrics)
    try:
        model_version = f"adaboost_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': adaboost.get_params().get('n_estimators', None)}
        utils.log_model_version_sql(model_version, description="AdaBoost base model",
                                    config={'params': cfg, 'metrics': adaboost_metrics})
        logger.info("Logged AdaBoost model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log AdaBoost version: %s", e)
    if os.path.exists(adaboost_final_path):
        logger.info("AdaBoost final already trained. Loading %s...", adaboost_final_path)
        with open(adaboost_final_path, "rb") as f:
            adaboost_final = pickle.load(f)
    else:
        logger.info("Training AdaBoost final (filtered)...")
        adaboost_final = clone(adaboost)
        adaboost_final.fit(X_train_shap, y_train_res)
        with open(adaboost_final_path, "wb") as f:
            pickle.dump(adaboost_final, f)
    adaboost_final_pred = adaboost_final.predict(X_test_shap)
    adaboost_final_proba = adaboost_final.predict_proba(X_test_shap)
    adaboost_final_metrics = {
        "Precision": precision_score(y_test, adaboost_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, adaboost_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, adaboost_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, adaboost_final_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, adaboost_final_proba, multi_class='ovr') if adaboost_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("AdaBoost final metrics: %s", adaboost_final_metrics)
    try:
        model_version = f"adaboost_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': adaboost_final.get_params().get('n_estimators', None), 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="AdaBoost final (top-k features)",
                                    config={'params': cfg, 'metrics': adaboost_final_metrics})
        logger.info("Logged AdaBoost final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log AdaBoost final version: %s", e)
    # Reshape for sequential models
    X_train_res_resh = X_train_res.reshape((X_train_res.shape[0], X_train_res.shape[1], 1))
    X_test_resh = X_test_scaled.reshape((X_test_scaled.shape[0], X_test_scaled.shape[1], 1))
    X_train_shap_resh = X_train_shap.reshape((X_train_shap.shape[0], X_train_shap.shape[1], 1))
    X_test_shap_resh = X_test_shap.reshape((X_test_shap.shape[0], X_test_shap.shape[1], 1))
    if os.path.exists(lstm_path):
        logger.info("LSTM already trained. Loading %s...", lstm_path)
        lstm = load_model(lstm_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
    else:
        logger.info("Training LSTM...")
        lstm = Sequential([
            LSTM(128, input_shape=(X_train_res.shape[1], 1), return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dropout(0.2),
            Dense(n_classes, activation='softmax')
        ])
        lstm.compile(optimizer=Adam(learning_rate=1e-3),
                     loss=focal_loss,
                     metrics=['accuracy'])
        lstm.fit(X_train_res_resh, y_train_res, epochs=50, batch_size=128, validation_split=0.15, callbacks=callbacks, verbose=0, class_weight=class_weight_for_keras)
        lstm.save(lstm_path)
    lstm_proba = lstm.predict(X_test_resh, verbose=0)
    lstm_pred = np.argmax(lstm_proba, axis=1)
    lstm_metrics = {
        "Precision": precision_score(y_test, lstm_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, lstm_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, lstm_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, lstm_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, lstm_proba, multi_class='ovr') if lstm_proba.shape[1] > 1 else np.nan
    }
    logger.info("LSTM metrics: %s", lstm_metrics)
    try:
        model_version = f"lstm_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'layers': 'LSTM(128)-LSTM(64)'}
        utils.log_model_version_sql(model_version, description="LSTM base model",
                                    config={'params': cfg, 'metrics': lstm_metrics})
        logger.info("Logged LSTM model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log LSTM version: %s", e)
    if os.path.exists(att_lstm_path):
        logger.info("Attention-LSTM already trained. Loading %s...", att_lstm_path)
        att_lstm = load_model(att_lstm_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
    else:
        logger.info("Training Attention-based LSTM...")
        input_seq = Input(shape=(X_train_res.shape[1], 1))
        lstm_out = LSTM(128, return_sequences=True)(input_seq)
        attention_out = MultiHeadAttention(num_heads=4, key_dim=128)(lstm_out, lstm_out)
        attention_out = LayerNormalization()(attention_out)
        attention_out = Flatten()(attention_out)
        output = Dense(n_classes, activation='softmax')(attention_out)
        att_lstm = Model(input_seq, output)
        att_lstm.compile(optimizer=Adam(learning_rate=1e-3),
                         loss=focal_loss,
                         metrics=['accuracy'])
        att_lstm.fit(X_train_res_resh, y_train_res, epochs=50, batch_size=128, validation_split=0.15, callbacks=callbacks, verbose=0, class_weight=class_weight_for_keras)
        att_lstm.save(att_lstm_path)
    att_lstm_proba = att_lstm.predict(X_test_resh, verbose=0)
    att_lstm_pred = np.argmax(att_lstm_proba, axis=1)
    att_lstm_metrics = {
        "Precision": precision_score(y_test, att_lstm_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, att_lstm_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, att_lstm_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, att_lstm_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, att_lstm_proba, multi_class='ovr') if att_lstm_proba.shape[1] > 1 else np.nan
    }
    logger.info("Attention-LSTM metrics: %s", att_lstm_metrics)
    try:
        model_version = f"att_lstm_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'layers': 'LSTM(128)-Attention'}
        utils.log_model_version_sql(model_version, description="Attention-based LSTM model",
                                    config={'params': cfg, 'metrics': att_lstm_metrics})
        logger.info("Logged Attention-LSTM model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log Attention-LSTM version: %s", e)
    if os.path.exists(cnn_path):
        logger.info("CNN already trained. Loading %s...", cnn_path)
        cnn = load_model(cnn_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
    else:
        logger.info("Training CNN...")
        cnn = Sequential([
            Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train_res.shape[1], 1)),
            MaxPooling1D(pool_size=2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(n_classes, activation='softmax')
        ])
        cnn.compile(optimizer=Adam(learning_rate=1e-3),
                    loss=focal_loss,
                    metrics=['accuracy'])
        cnn.fit(X_train_res_resh, y_train_res, epochs=50, batch_size=128, validation_split=0.15, callbacks=callbacks, verbose=0, class_weight=class_weight_for_keras)
        cnn.save(cnn_path)
    cnn_proba = cnn.predict(X_test_resh, verbose=0)
    cnn_pred = np.argmax(cnn_proba, axis=1)
    cnn_metrics = {
        "Precision": precision_score(y_test, cnn_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, cnn_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, cnn_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, cnn_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, cnn_proba, multi_class='ovr') if cnn_proba.shape[1] > 1 else np.nan
    }
    logger.info("CNN metrics: %s", cnn_metrics)
    try:
        model_version = f"cnn_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'layers': 'Conv1D(64)-Dense(128)'}
        utils.log_model_version_sql(model_version, description="CNN model",
                                    config={'params': cfg, 'metrics': cnn_metrics})
        logger.info("Logged CNN model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log CNN version: %s", e)
    if os.path.exists(lightgbm_path):
        logger.info("LightGBM already trained. Loading %s...", lightgbm_path)
        with open(lightgbm_path, "rb") as f:
            lightgbm = pickle.load(f)
    else:
        logger.info("Optimizing and training LightGBM with Optuna...")
        def objective_lightgbm(trial):
            n_estimators = trial.suggest_int('n_estimators', 500, 1000)
            learning_rate = trial.suggest_float('learning_rate', 0.01, 0.1, log=True)
            max_depth = trial.suggest_int('max_depth', 5, 10)
            num_leaves = trial.suggest_int('num_leaves', 20, 100)
            subsample = trial.suggest_float('subsample', 0.7, 1.0)
            colsample_bytree = trial.suggest_float('colsample_bytree', 0.7, 1.0)
            lightgbm_opt = LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, num_leaves=num_leaves,
                                          subsample=subsample, colsample_bytree=colsample_bytree, random_state=rng, class_weight='balanced', verbose=-1)
            score = cross_val_score(lightgbm_opt, X_train_res, y_train_res, cv=3, scoring='f1_macro').mean()
            return score
        study_lightgbm = optuna.create_study(direction='maximize')
        study_lightgbm.optimize(objective_lightgbm, n_trials=20)
        best_params_lightgbm = study_lightgbm.best_params
        lightgbm = LGBMClassifier(**best_params_lightgbm, random_state=rng, class_weight='balanced', verbose=-1)
        lightgbm.fit(X_train_res, y_train_res)
        with open(lightgbm_path, "wb") as f:
            pickle.dump(lightgbm, f)
    lightgbm_pred = lightgbm.predict(X_test_scaled)
    lightgbm_proba = lightgbm.predict_proba(X_test_scaled)
    lightgbm_metrics = {
        "Precision": precision_score(y_test, lightgbm_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, lightgbm_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, lightgbm_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, lightgbm_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, lightgbm_proba, multi_class='ovr') if lightgbm_proba.shape[1] > 1 else np.nan
    }
    logger.info("LightGBM metrics: %s", lightgbm_metrics)
    try:
        model_version = f"lightgbm_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': lightgbm.get_params().get('n_estimators', None)}
        utils.log_model_version_sql(model_version, description="LightGBM base model",
                                    config={'params': cfg, 'metrics': lightgbm_metrics})
        logger.info("Logged LightGBM model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log LightGBM version: %s", e)
    if os.path.exists(lightgbm_final_path):
        logger.info("LightGBM final already trained. Loading %s...", lightgbm_final_path)
        with open(lightgbm_final_path, "rb") as f:
            lightgbm_final = pickle.load(f)
    else:
        logger.info("Training LightGBM final (filtered)...")
        lightgbm_final = clone(lightgbm)
        lightgbm_final.fit(X_train_shap, y_train_res)
        with open(lightgbm_final_path, "wb") as f:
            pickle.dump(lightgbm_final, f)
    lightgbm_final_pred = lightgbm_final.predict(X_test_shap)
    lightgbm_final_proba = lightgbm_final.predict_proba(X_test_shap)
    lightgbm_final_metrics = {
        "Precision": precision_score(y_test, lightgbm_final_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, lightgbm_final_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, lightgbm_final_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, lightgbm_final_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, lightgbm_final_proba, multi_class='ovr') if lightgbm_final_proba.shape[1] > 1 else np.nan
    }
    logger.info("LightGBM final metrics: %s", lightgbm_final_metrics)
    try:
        model_version = f"lightgbm_final_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': lightgbm_final.get_params().get('n_estimators', None), 'features_kept': len(idxs)}
        utils.log_model_version_sql(model_version, description="LightGBM final (top-k features)",
                                    config={'params': cfg, 'metrics': lightgbm_final_metrics})
        logger.info("Logged LightGBM final model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log LightGBM final version: %s", e)
    if os.path.exists(patchtst_path):
        logger.info("PatchTST already trained. Loading %s...", patchtst_path)
        patchtst = load_model(patchtst_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
    else:
        logger.info("Training PatchTST...")
        input_seq = Input(shape=(X_train_res.shape[1], 1))
        patch = Conv1D(filters=64, kernel_size=8, strides=8, padding='same', activation='relu')(input_seq)
        att = MultiHeadAttention(num_heads=4, key_dim=64)(patch, patch)
        att = LayerNormalization()(att)
        att = Flatten()(att)
        output = Dense(n_classes, activation='softmax')(att)
        patchtst = Model(input_seq, output)
        patchtst.compile(optimizer=Adam(learning_rate=1e-3), loss=focal_loss, metrics=['accuracy'])
        patchtst.fit(X_train_res_resh, y_train_res, epochs=50, batch_size=128, validation_split=0.15, callbacks=callbacks, verbose=0, class_weight=class_weight_for_keras)
        patchtst.save(patchtst_path)
    patchtst_proba = patchtst.predict(X_test_resh, verbose=0)
    patchtst_pred = np.argmax(patchtst_proba, axis=1)
    patchtst_metrics = {
        "Precision": precision_score(y_test, patchtst_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, patchtst_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, patchtst_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, patchtst_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, patchtst_proba, multi_class='ovr') if patchtst_proba.shape[1] > 1 else np.nan
    }
    logger.info("PatchTST metrics: %s", patchtst_metrics)
    try:
        model_version = f"patchtst_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'layers': 'ConvPatch-Attention'}
        utils.log_model_version_sql(model_version, description="PatchTST model",
                                    config={'params': cfg, 'metrics': patchtst_metrics})
        logger.info("Logged PatchTST model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log PatchTST version: %s", e)
    if os.path.exists(eec_path):
        logger.info("EEC already trained. Loading %s...", eec_path)
        with open(eec_path, "rb") as f:
            eec = pickle.load(f)
    else:
        eec = EasyEnsembleClassifier(estimator=XGBClassifier(n_estimators=100, random_state=rng), n_estimators=10,
                                     sampling_strategy='auto', random_state=rng)
        eec.fit(X_train_res, y_train_res)
        with open(eec_path, "wb") as f:
            pickle.dump(eec, f)
    eec_pred = eec.predict(X_test_scaled)
    eec_proba = eec.predict_proba(X_test_scaled)
    eec_metrics = {
        "Precision": precision_score(y_test, eec_pred, average='macro', zero_division=0),
        "Recall": recall_score(y_test, eec_pred, average='macro', zero_division=0),
        "F1": f1_score(y_test, eec_pred, average='macro', zero_division=0),
        "AUC_PR": average_precision_score(y_test_bin, eec_proba, average='macro') if y_test_bin.size > 0 else np.nan,
        "AUC_ROC": roc_auc_score(y_test, eec_proba, multi_class='ovr') if eec_proba.shape[1] > 1 else np.nan
    }
    logger.info("EEC metrics: %s", eec_metrics)
    try:
        model_version = f"eec_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        cfg = {'n_estimators': eec.get_params().get('n_estimators', None)}
        utils.log_model_version_sql(model_version, description="EasyEnsembleClassifier",
                                    config={'params': cfg, 'metrics': eec_metrics})
        logger.info("Logged EEC model version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log EEC version: %s", e)
    # Binary classification (attack vs Benign) for models that are suitable for binary classification
    # These models are: XGBoost, RandomForest, MLP
    # Because XGBoost and RandomForest are tree-based models that handle imbalanced data well with class weights and sampling strategies.
    # MLP is a neural network that can learn complex decision boundaries and supports focal loss for imbalanced classes.
    if 'benign' in label_encoder.classes_:
        benign_idx = np.where(label_encoder.classes_ == 'benign')[0][0]
        y_train_bin = (y_train_res != benign_idx).astype(int)
        y_test_bin = (y_test != benign_idx).astype(int)
        # Binary RF
        rf_bin_path = os.path.join(output_dir, "rf_bin.pkl")
        if os.path.exists(rf_bin_path):
            logger.info("Binary RF already trained. Loading %s...", rf_bin_path)
            with open(rf_bin_path, "rb") as f:
                rf_bin = pickle.load(f)
        else:
            logger.info("Optimizing and training Binary RandomForest with Optuna...")
            def objective_rf_bin(trial):
                n_estimators = trial.suggest_int('n_estimators', 100, 500)
                max_depth = trial.suggest_int('max_depth', 5, 15)
                min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
                min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 5)
                rf_opt_bin = BalancedRandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                                                            sampling_strategy='all', replacement=False, random_state=rng, n_jobs=-1)
                score = cross_val_score(rf_opt_bin, X_train_res, y_train_bin, cv=3, scoring='f1').mean()
                return score
            study_rf_bin = optuna.create_study(direction='maximize')
            study_rf_bin.optimize(objective_rf_bin, n_trials=20)
            best_params_rf_bin = study_rf_bin.best_params
            rf_bin = BalancedRandomForestClassifier(**best_params_rf_bin, sampling_strategy='all', replacement=False, random_state=rng, n_jobs=-1)
            rf_bin.fit(X_train_res, y_train_bin)
            with open(rf_bin_path, "wb") as f:
                pickle.dump(rf_bin, f)
        rf_bin_pred = rf_bin.predict(X_test_scaled)
        rf_bin_proba = rf_bin.predict_proba(X_test_scaled)
        rf_bin_metrics = {
            "Precision": precision_score(y_test_bin, rf_bin_pred, zero_division=0),
            "Recall": recall_score(y_test_bin, rf_bin_pred, zero_division=0),
            "F1": f1_score(y_test_bin, rf_bin_pred, zero_division=0),
            "AUC_ROC": roc_auc_score(y_test_bin, rf_bin_proba[:, 1]) if rf_bin_proba.shape[1] > 1 else np.nan
        }
        logger.info("Binary RF metrics: %s", rf_bin_metrics)
        # Binary XGB
        xgb_bin_path = os.path.join(output_dir, "xgb_bin.pkl")
        if os.path.exists(xgb_bin_path):
            logger.info("Binary XGB already trained. Loading %s...", xgb_bin_path)
            with open(xgb_bin_path, "rb") as f:
                xgb_bin = pickle.load(f)
        else:
            logger.info("Optimizing and training Binary XGBoost with Optuna...")
            X_tr_sub_bin, X_val_bin, y_tr_sub_bin, y_val_bin = train_test_split(X_train_res, y_train_bin, test_size=0.15, stratify=y_train_bin,
                                                                                random_state=rng)
            def objective_xgb_bin(trial):
                n_estimators = trial.suggest_int('n_estimators', 500, 1000)
                learning_rate = trial.suggest_float('learning_rate', 0.01, 0.1, log=True)
                max_depth = trial.suggest_int('max_depth', 5, 10)
                reg_lambda = trial.suggest_float('reg_lambda', 0.5, 2.0)
                reg_alpha = trial.suggest_float('reg_alpha', 0.1, 1.0)
                subsample = trial.suggest_float('subsample', 0.7, 1.0)
                colsample_bytree = trial.suggest_float('colsample_bytree', 0.7, 1.0)
                xgb_opt_bin = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, reg_lambda=reg_lambda, reg_alpha=reg_alpha, subsample=subsample,
                                            colsample_bytree=colsample_bytree, random_state=rng, n_jobs=-1, objective='binary:logistic',
                                            eval_metric='aucpr', use_label_encoder=False)
                xgb_opt_bin.fit(X_tr_sub_bin, y_tr_sub_bin, eval_set=[(X_val_bin, y_val_bin)], verbose=False)
                val_preds_bin = xgb_opt_bin.predict(X_val_bin)
                score = f1_score(y_val_bin, val_preds_bin)
                return score
            study_xgb_bin = optuna.create_study(direction='maximize')
            study_xgb_bin.optimize(objective_xgb_bin, n_trials=20)
            best_params_xgb_bin = study_xgb_bin.best_params
            xgb_bin = XGBClassifier(**best_params_xgb_bin, random_state=rng, n_jobs=-1, objective='binary:logistic',
                                    eval_metric='aucpr', use_label_encoder=False)
            xgb_bin.fit(X_tr_sub_bin, y_tr_sub_bin, eval_set=[(X_val_bin, y_val_bin)], verbose=False)
            with open(xgb_bin_path, "wb") as f:
                pickle.dump(xgb_bin, f)
        xgb_bin_pred = xgb_bin.predict(X_test_scaled)
        xgb_bin_proba = xgb_bin.predict_proba(X_test_scaled)
        xgb_bin_metrics = {
            "Precision": precision_score(y_test_bin, xgb_bin_pred, zero_division=0),
            "Recall": recall_score(y_test_bin, xgb_bin_pred, zero_division=0),
            "F1": f1_score(y_test_bin, xgb_bin_pred, zero_division=0),
            "AUC_ROC": roc_auc_score(y_test_bin, xgb_bin_proba[:, 1]) if xgb_bin_proba.shape[1] > 1 else np.nan
        }
        logger.info("Binary XGB metrics: %s", xgb_bin_metrics)
        # Binary MLP
        mlp_bin_path = os.path.join(output_dir, "mlp_bin.keras")
        if os.path.exists(mlp_bin_path):
            logger.info("Binary MLP already trained. Loading %s...", mlp_bin_path)
            mlp_bin = load_model(mlp_bin_path, custom_objects={'loss': focal_loss, 'focal_loss': focal_loss})
        else:
            logger.info("Optimizing and training Binary MLP with Optuna...")
            X_mlp_tr_bin, X_mlp_val_bin, y_mlp_tr_bin, y_mlp_val_bin = train_test_split(X_train_res, y_train_bin, test_size=0.15,
                                                                                        stratify=y_train_bin, random_state=rng)
            def objective_mlp_bin(trial):
                lr = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
                dropout1 = trial.suggest_float('dropout1', 0.1, 0.5)
                dropout2 = trial.suggest_float('dropout2', 0.1, 0.5)
                mlp_opt_bin = Sequential([
                    Dense(256, activation='relu', input_shape=(X_train_res.shape[1],)),
                    BatchNormalization(),
                    Dropout(dropout1),
                    Dense(128, activation='relu'),
                    BatchNormalization(),
                    Dropout(dropout2),
                    Dense(1, activation='sigmoid')
                ])
                optimizer = Adam(learning_rate=lr)
                mlp_opt_bin.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
                history = mlp_opt_bin.fit(X_mlp_tr_bin, y_mlp_tr_bin, validation_data=(X_mlp_val_bin, y_mlp_val_bin), epochs=80, batch_size=128, callbacks=callbacks,
                                          verbose=0)
                val_loss = min(history.history['val_loss'])
                return -val_loss
            study_mlp_bin = optuna.create_study(direction='maximize')
            study_mlp_bin.optimize(objective_mlp_bin, n_trials=20)
            best_params_mlp_bin = study_mlp_bin.best_params
            mlp_bin = Sequential([
                Dense(256, activation='relu', input_shape=(X_train_res.shape[1],)),
                BatchNormalization(),
                Dropout(best_params_mlp_bin['dropout1']),
                Dense(128, activation='relu'),
                BatchNormalization(),
                Dropout(best_params_mlp_bin['dropout2']),
                Dense(1, activation='sigmoid')
            ])
            optimizer = Adam(learning_rate=best_params_mlp_bin['lr'])
            mlp_bin.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
            mlp_bin.fit(X_mlp_tr_bin, y_mlp_tr_bin, validation_data=(X_mlp_val_bin, y_mlp_val_bin), epochs=80, batch_size=128, callbacks=callbacks,
                        verbose=0)
            mlp_bin.save(mlp_bin_path)
        mlp_bin_proba = mlp_bin.predict(X_test_scaled, verbose=0)
        mlp_bin_pred = (mlp_bin_proba > 0.5).astype(int).ravel()
        mlp_bin_metrics = {
            "Precision": precision_score(y_test_bin, mlp_bin_pred, zero_division=0),
            "Recall": recall_score(y_test_bin, mlp_bin_pred, zero_division=0),
            "F1": f1_score(y_test_bin, mlp_bin_pred, zero_division=0),
            "AUC_ROC": roc_auc_score(y_test_bin, mlp_bin_proba.ravel())
        }
        logger.info("Binary MLP metrics: %s", mlp_bin_metrics)
        # Binary RUSBoost
        rusboost_bin_path = os.path.join(output_dir, "rusboost_bin.pkl")
        if os.path.exists(rusboost_bin_path):
            logger.info("Binary RUSBoost already trained. Loading %s...", rusboost_bin_path)
            with open(rusboost_bin_path, "rb") as f:
                rusboost_bin = pickle.load(f)
        else:
            logger.info("Optimizing and training Binary RUSBoost with Optuna...")
            def objective_rusboost_bin(trial):
                n_estimators = trial.suggest_int('n_estimators', 50, 200)
                learning_rate = trial.suggest_float('learning_rate', 0.01, 1.0)
                rusboost_opt_bin = RUSBoostClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=rng)
                score = cross_val_score(rusboost_opt_bin, X_train_res, y_train_bin, cv=3, scoring='f1').mean()
                return score
            study_rusboost_bin = optuna.create_study(direction='maximize')
            study_rusboost_bin.optimize(objective_rusboost_bin, n_trials=20)
            best_params_rusboost_bin = study_rusboost_bin.best_params
            rusboost_bin = RUSBoostClassifier(**best_params_rusboost_bin, random_state=rng)
            rusboost_bin.fit(X_train_res, y_train_bin)
            with open(rusboost_bin_path, "wb") as f:
                pickle.dump(rusboost_bin, f)
        rusboost_bin_pred = rusboost_bin.predict(X_test_scaled)
        rusboost_bin_proba = rusboost_bin.predict_proba(X_test_scaled)
        rusboost_bin_metrics = {
            "Precision": precision_score(y_test_bin, rusboost_bin_pred, zero_division=0),
            "Recall": recall_score(y_test_bin, rusboost_bin_pred, zero_division=0),
            "F1": f1_score(y_test_bin, rusboost_bin_pred, zero_division=0),
            "AUC_ROC": roc_auc_score(y_test_bin, rusboost_bin_proba[:, 1]) if rusboost_bin_proba.shape[1] > 1 else np.nan
        }
        logger.info("Binary RUSBoost metrics: %s", rusboost_bin_metrics)
    logger.info("Starting stacking (OOF preds) for base models...")
    def build_mlp_local(input_dim, n_classes, lr=1e-3):
        return utils.build_mlp(input_dim, n_classes, lr=lr)
    def build_lstm_local(input_dim, n_classes):
        model = Sequential([
            LSTM(128, input_shape=(input_dim, 1), return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dropout(0.2),
            Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=1e-3), loss=focal_loss, metrics=['accuracy'])
        return model
    def build_att_lstm_local(input_dim, n_classes):
        input_seq = Input(shape=(input_dim, 1))
        lstm_out = LSTM(128, return_sequences=True)(input_seq)
        attention_out = MultiHeadAttention(num_heads=4, key_dim=128)(lstm_out, lstm_out)
        attention_out = LayerNormalization()(attention_out)
        attention_out = Flatten()(attention_out)
        output = Dense(n_classes, activation='softmax')(attention_out)
        model = Model(input_seq, output)
        model.compile(optimizer=Adam(learning_rate=1e-3), loss=focal_loss, metrics=['accuracy'])
        return model
    def build_cnn_local(input_dim, n_classes):
        model = Sequential([
            Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(input_dim, 1)),
            MaxPooling1D(pool_size=2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=1e-3), loss=focal_loss, metrics=['accuracy'])
        return model
    def build_patchtst_local(input_dim, n_classes):
        input_seq = Input(shape=(input_dim, 1))
        patch = Conv1D(filters=64, kernel_size=8, strides=8, padding='same', activation='relu')(input_seq)
        att = MultiHeadAttention(num_heads=4, key_dim=64)(patch, patch)
        att = LayerNormalization()(att)
        att = Flatten()(att)
        output = Dense(n_classes, activation='softmax')(att)
        model = Model(input_seq, output)
        model.compile(optimizer=Adam(learning_rate=1e-3), loss=focal_loss, metrics=['accuracy'])
        return model
    base_models_with_feats = []
    try:
        keras_stack_est = KerasModelSklearnAdapter(
            build_fn=build_mlp_local,
            input_dim=X_train_res.shape[1],
            n_classes=n_classes,
            lr=1e-3,
            epochs=30,
            batch_size=128,
            verbose=0,
            class_weight=class_weight_for_keras
        )
        keras_stack_est_topk = KerasModelSklearnAdapter(
            build_fn=build_mlp_local,
            input_dim=len(idxs),
            n_classes=n_classes,
            lr=1e-3,
            epochs=30,
            batch_size=128,
            verbose=0,
            class_weight=class_weight_for_keras
        )
        lstm_wrapper = KerasModelSklearnAdapter(
            build_fn=build_lstm_local,
            input_dim=X_train_res.shape[1],
            n_classes=n_classes,
            epochs=30,
            batch_size=128,
            verbose=0,
            class_weight=class_weight_for_keras
        )
        att_lstm_wrapper = KerasModelSklearnAdapter(
            build_fn=build_att_lstm_local,
            input_dim=X_train_res.shape[1],
            n_classes=n_classes,
            epochs=30,
            batch_size=128,
            verbose=0,
            class_weight=class_weight_for_keras
        )
        cnn_wrapper = KerasModelSklearnAdapter(
            build_fn=build_cnn_local,
            input_dim=X_train_res.shape[1],
            n_classes=n_classes,
            epochs=30,
            batch_size=128,
            verbose=0,
            class_weight=class_weight_for_keras
        )
        patchtst_wrapper = KerasModelSklearnAdapter(
            build_fn=build_patchtst_local,
            input_dim=X_train_res.shape[1],
            n_classes=n_classes,
            epochs=30,
            batch_size=128,
            verbose=0,
            class_weight=class_weight_for_keras
        )
        base_models_with_feats = [
            ("rf_full", clone(rf), None),
            ("xgb_full", clone(xgb), None),
            ("mlp_full", keras_stack_est, None),
            ("rf_topk", clone(rf), np.array(idxs, dtype=int)),
            ("xgb_topk", clone(xgb), np.array(idxs, dtype=int)),
            ("mlp_topk", keras_stack_est_topk, np.array(idxs, dtype=int)),
            ("eec", clone(eec), None),
            ("svm", clone(svm), None),
            ("logreg", clone(logreg), None),
            ("nb", clone(nb), None),
            ("dt_full", clone(dt), None),
            ("dt_topk", clone(dt), np.array(idxs, dtype=int)),
            ("knn", clone(knn), None),
            ("catboost_full", clone(catboost), None),
            ("catboost_topk", clone(catboost), np.array(idxs, dtype=int)),
            ("adaboost_full", clone(adaboost), None),
            ("adaboost_topk", clone(adaboost), np.array(idxs, dtype=int)),
            ("lstm", lstm_wrapper, None),
            ("att_lstm", att_lstm_wrapper, None),
            ("cnn", cnn_wrapper, None),
            ("lightgbm_full", clone(lightgbm), None),
            ("lightgbm_topk", clone(lightgbm), np.array(idxs, dtype=int)),
            ("patchtst", patchtst_wrapper, None)
        ]
    except Exception as e:
        logger.exception("Preparing base models for stacking failed: %s", e)
        base_models_with_feats = [
            ("rf_full", BalancedRandomForestClassifier(n_estimators=200, random_state=rng, n_jobs=-1), None),
            ("xgb_full", XGBClassifier(n_estimators=400, learning_rate=0.05, random_state=rng, n_jobs=-1,
                                       objective='multi:softprob', use_label_encoder=False), None)
        ]
    logger.info("Generating mixed-feature OOF stacking matrix...")
    try:
        oof_train_stack, stacked_n_classes, oof_per_model = utils.get_oof_proba_mixed(base_models_with_feats,
                                                                                      X_train_res, y_train_res,
                                                                                      n_splits=5,
                                                                                      rng=rng)
        logger.info("OOF stacking matrix shape (train): %s", oof_train_stack.shape)
    except Exception as e:
        logger.exception("get_oof_proba_mixed failed: %s", e)
        try:
            n_train = X_train_res.shape[0]
            oof_train_stack = np.zeros((n_train, len(base_models_with_feats) * n_classes))
            stacked_n_classes = n_classes
            logger.warning("Fallback OOF matrix created with zeros.")
        except Exception as e2:
            logger.exception("Fallback OOF creation failed: %s", e2)
            raise
    stack_scaler = _StandardScaler()
    oof_train_stack_scaled = stack_scaler.fit_transform(oof_train_stack)
    retrain_meta = True
    if os.path.exists(meta_stack_path):
        logger.info("Meta stack exists. Loading %s...", meta_stack_path)
        with open(meta_stack_path, "rb") as f:
            meta_data = pickle.load(f)
            saved_base = meta_data.get('base_models', [])
            if len(saved_base) == len(base_models_with_feats):
                meta = meta_data['meta']
                retrain_meta = False
                logger.info("Loaded meta with matching stack config (%d bases).", len(saved_base))
            else:
                logger.info("Stack config changed (saved %d vs current %d), will retrain meta...", len(saved_base), len(base_models_with_feats))
    if retrain_meta:
        logger.info("Training new meta model...")
        try:
            meta = LogisticRegression(max_iter=2000, multi_class='multinomial', C=1.0)
            meta.fit(oof_train_stack_scaled, y_train_res)
            logger.info("Meta LogisticRegression trained.")
        except Exception as me:
            logger.warning("Meta LogisticRegression failed, fallback to XGB: %s", me)
            try:
                meta = clone(xgb)
                meta.fit(oof_train_stack_scaled, y_train_res)
                logger.info("Meta XGB trained as fallback.")
            except Exception as e:
                logger.exception("Meta training failed: %s", e)
                class Majority:
                    def fit(self, X, y):
                        from collections import Counter
                        self.mode_ = Counter(y).most_common(1)[0][0]
                        return self
                    def predict(self, X):
                        return np.full((X.shape[0],), fill_value=self.mode_, dtype=int)
                meta = Majority()
                meta.fit(None, y_train_res)
                logger.info("Meta majority baseline used.")
        with open(meta_stack_path, "wb") as f:
            base_summary = []
            for nm, m, fi in base_models_with_feats:
                try:
                    params = m.get_params() if hasattr(m, 'get_params') else None
                    if isinstance(params, dict):
                        params = {k: v for k, v in params.items() if not callable(v)}
                except Exception:
                    params = None
                base_summary.append((nm, params, fi))
            pickle.dump({'meta': meta, 'base_models': base_summary, 'label_encoder_classes': label_encoder.classes_}, f)
        logger.info("Saved new meta stack after retrain.")
    try:
        model_version = f"meta_stack_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        try:
            meta_params = meta.get_params() if 'meta' in globals() or 'meta' in locals() else {}
        except Exception:
            meta_params = {}
        metrics_meta = {}
        f1_val = None
        if 'stacked_f1' in globals() or 'stacked_f1' in locals():
            try:
                f1_val = float(stacked_f1)
            except Exception:
                f1_val = None
        else:
            try:
                if 'stack_test_scaled' in globals() or 'stack_test_scaled' in locals():
                    if 'meta' in globals() or 'meta' in locals():
                        pred_try = meta.predict(stack_test_scaled)
                        f1_val = float(f1_score(y_test, pred_try, average='macro', zero_division=0))
            except Exception:
                f1_val = None
        if f1_val is not None:
            metrics_meta['F1'] = f1_val
        else:
            metrics_meta['F1'] = None
        utils.log_model_version_sql(
            model_version,
            description="Stacked meta model",
            config={'params': meta_params, 'metrics': metrics_meta,
                    'base_models': [nm for nm, _, _ in base_models_with_feats]}
        )
        logger.info("Logged meta stack model version: %s (F1=%s)", model_version, metrics_meta.get('F1'))
    except Exception as e:
        logger.warning("Failed to log meta stack model version: %s", e)
    test_probas = []
    test_probas_names = []
    for name, m_proto, feat_idx in base_models_with_feats:
        mm = clone(m_proto)
        try:
            if feat_idx is None:
                mm.fit(X_train_res, y_train_res)
                p_raw = mm.predict_proba(X_test_scaled)
                if hasattr(mm, 'classes_'):
                    model_classes = np.array(mm.classes_, dtype=int)
                else:
                    model_classes = np.arange(p_raw.shape[1], dtype=int)
                p = utils.align_proba_to_labels(p_raw, model_classes, np.arange(n_classes))
            else:
                mm.fit(X_train_res[:, feat_idx], y_train_res)
                p_raw = mm.predict_proba(X_test_scaled[:, feat_idx])
                if hasattr(mm, 'classes_'):
                    model_classes = np.array(mm.classes_, dtype=int)
                else:
                    model_classes = np.arange(p_raw.shape[1], dtype=int)
                p = utils.align_proba_to_labels(p_raw, model_classes, np.arange(n_classes))
            if p.shape[1] != n_classes:
                newp = np.zeros((p.shape[0], n_classes))
                newp[:, :min(p.shape[1], n_classes)] = p[:, :min(p.shape[1], n_classes)]
                p = newp
        except Exception as e:
            logger.exception("Fitting/predicting base model %s failed: %s", name, e)
            pred = mm.predict(X_test_scaled if feat_idx is None else X_test_scaled[:, feat_idx])
            p = np.zeros((len(pred), n_classes))
            p[np.arange(len(pred)), pred] = 1.0
        test_probas.append(p)
        test_probas_names.append(name)
    stack_test = np.hstack(test_probas)
    stack_test_scaled = stack_scaler.transform(stack_test)
    meta_pred = meta.predict(stack_test_scaled)
    stacked_f1 = f1_score(y_test, meta_pred, average='macro', zero_division=0)
    logger.info("Stacked meta metrics (F1 macro)=%.4f", stacked_f1)
    np.save(os.path.join(output_dir, "oof_stack_train.npy"), oof_train_stack)
    logger.info("Saved stacking artifacts to %s", output_dir)
    try:
        X_hold_train, X_hold_val, y_hold_train, y_hold_val = train_test_split(X_train_res, y_train_res, test_size=0.15,
                                                                              stratify=y_train_res,
                                                                              random_state=rng)
        hold_probas = []
        for idx, (name, m_proto, feat_idx) in enumerate(base_models_with_feats):
            m_clone = clone(m_proto)
            try:
                if feat_idx is None:
                    m_clone.fit(X_hold_train, y_hold_train)
                    p_hold_raw = m_clone.predict_proba(X_hold_val)
                    model_classes = np.array(m_clone.classes_) if hasattr(m_clone, 'classes_') else None
                    p_hold = utils.align_proba_to_labels(p_hold_raw, model_classes, np.arange(n_classes))
                else:
                    m_clone.fit(X_hold_train[:, feat_idx], y_hold_train)
                    p_hold_raw = m_clone.predict_proba(X_hold_val[:, feat_idx])
                    model_classes = np.array(m_clone.classes_) if hasattr(m_clone, 'classes_') else None
                    p_hold = utils.align_proba_to_labels(p_hold_raw, model_classes, np.arange(n_classes))
            except Exception as e:
                logger.warning("Holdout fit failed for %s: %s. Using constant predict.", name, e)
                p_hold = np.zeros((X_hold_val.shape[0], n_classes))
                p_hold[np.arange(X_hold_val.shape[0]), np.bincount(y_hold_train).argmax()] = 1.0
            hold_probas.append(p_hold)
        best_weights, best_f1 = utils.find_best_weights_val(hold_probas, y_hold_val, step=0.05, max_random_iters=2000,
                                                            rng=rng)
        if best_weights is None:
            best_weights = np.ones(len(test_probas)) / float(len(test_probas))
            logger.info("Weight search returned None, fallback to equal weights.")
        logger.info("Best ensemble weights (found on holdout) = %s, F1_hold=%.4f", best_weights, best_f1)
        stacked_avg_proba = sum(best_weights[i] * test_probas[i] for i in range(len(test_probas)))
        avg_pred = np.argmax(stacked_avg_proba, axis=1)
        avg_f1 = f1_score(y_test, avg_pred, average='macro', zero_division=0)
        logger.info("Simple weighted ensemble (holdout-tuned) F1 macro = %.4f", avg_f1)
    except Exception as e:
        logger.warning("Averaged ensemble computation failed: %s", e)
        try:
            avg_proba = np.mean(np.stack([p for p in test_probas], axis=0), axis=0)
            avg_pred = np.argmax(avg_proba, axis=1)
            avg_f1 = f1_score(y_test, avg_pred, average='macro', zero_division=0)
            logger.info("Simple ensemble (avg) F1 macro = %.4f", avg_f1)
        except Exception as ee:
            logger.warning("Fallback averaged ensemble also failed: %s", ee)
    try:
        model_version = f"ensemble_avg_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        utils.log_model_version_sql(model_version, description="Simple averaged ensemble (base model probs averaged)",
                                    config={'metrics': {'F1': float(avg_f1) if 'avg_f1' in locals() else None},
                                            'base_models': [nm for nm, _, _ in base_models_with_feats]})
        logger.info("Logged simple average ensemble version: %s", model_version)
    except Exception as e:
        logger.warning("Failed to log ensemble avg version: %s", e)
    def predict_with_overrides(X_for_binary, multiclass_proba, label_encoder, binary_models, binary_thresholds,
                               default_label='benign'):
        classes = label_encoder.classes_
        default_idx = int(np.where(classes == default_label)[0][0]) if default_label in classes else 0
        preds = np.argmax(multiclass_proba, axis=1).astype(int)
        for cname, model in binary_models.items():
            thr = binary_thresholds.get(cname, 0.5)
            try:
                proba_bin = model.predict_proba(X_for_binary)[:, 1]
            except Exception:
                predbin = model.predict(X_for_binary)
                proba_bin = predbin.astype(float)
            pos_idx = np.where(proba_bin >= thr)[0]
            if len(pos_idx) > 0:
                cid = int(np.where(label_encoder.classes_ == cname)[0][0])
                preds[pos_idx] = cid
        return preds
    multiclass_proba_to_use = xgb.predict_proba(X_test_scaled)
    if 'xgb_cal_proba' in locals():
        multiclass_proba_to_use = xgb_cal_proba
    preds_with_bin = predict_with_overrides(X_test_scaled, multiclass_proba_to_use, label_encoder, binary_models,
                                            binary_thresholds, default_label='benign')
    logger.info("Precision with binary overrides: %.4f",
                precision_score(y_test, preds_with_bin, average='macro', zero_division=0))
    logger.info("y_test value counts: %s", pd.Series(y_test).value_counts().to_dict())
    plt.figure(figsize=(9, 6))
    try:
        if len(binary_models) > 0:
            bin_scores = []
            for model in binary_models.values():
                bin_scores.append(model.predict_proba(X_test_scaled)[:, 1])
            if bin_scores:
                binary_scores = np.max(np.vstack(bin_scores), axis=0)
            else:
                binary_scores = 1.0 - multiclass_proba_to_use[:, int(np.where(label_encoder.classes_ == 'benign')[0][
                                                                         0])] if 'benign' in label_encoder.classes_ else np.max(
                    multiclass_proba_to_use, axis=1)
        else:
            if 'benign' in label_encoder.classes_:
                bidx = int(np.where(label_encoder.classes_ == 'benign')[0][0])
                if multiclass_proba_to_use.shape[1] == len(label_encoder.classes_):
                    binary_scores = 1.0 - multiclass_proba_to_use[:, bidx]
                else:
                    binary_scores = np.max(multiclass_proba_to_use, axis=1)
            else:
                binary_scores = np.max(multiclass_proba_to_use, axis=1)
        if 'benign' in label_encoder.classes_:
            bidx = int(np.where(label_encoder.classes_ == 'benign')[0][0])
            y_test_attack_bin = (y_test != bidx).astype(int)
        else:
            y_test_attack_bin = np.ones_like(y_test).astype(int)
        p_b, r_b, _ = precision_recall_curve(y_test_attack_bin, binary_scores)
        ap_b = average_precision_score(y_test_attack_bin, binary_scores)
        plt.plot(r_b, p_b, label=f'benign_vs_attack (AP={ap_b:.3f})')
    except Exception as e:
        logger.warning("Binary PR curve failed: %s", e)
    train_counts = pd.Series(y_train_res).value_counts()
    test_counts = pd.Series(y_test).value_counts()
    labels_names = label_encoder.classes_
    top_by_train_idx = [i for i in train_counts.index.tolist() if labels_names[i] != 'benign']
    top_by_train = [labels_names[i] for i in top_by_train_idx]
    top_n = 4
    top_attacks_plot = []
    for lbl in top_by_train:
        idx = int(np.where(label_encoder.classes_ == lbl)[0][0])
        if test_counts.get(idx, 0) > 0:
            top_attacks_plot.append(lbl)
        if len(top_attacks_plot) >= top_n:
            break
    if len(top_attacks_plot) < top_n:
        for lbl in top_by_train:
            if lbl not in top_attacks_plot:
                top_attacks_plot.append(lbl)
            if len(top_attacks_plot) >= top_n:
                break
    for at in top_attacks_plot:
        at_idx = int(np.where(label_encoder.classes_ == at)[0][0])
        y_test_bin_for_at = (y_test == at_idx).astype(int)
        if y_test_bin_for_at.sum() == 0:
            logger.info("Skipping PR plot for %s: no positives in test", at)
            continue
        if at in binary_models:
            scores_at = binary_models[at].predict_proba(X_test_scaled)[:, 1]
        else:
            if multiclass_proba_to_use.shape[1] == len(label_encoder.classes_):
                scores_at = multiclass_proba_to_use[:, at_idx]
            else:
                preds_mc = np.argmax(multiclass_proba_to_use, axis=1)
                scores_at = (preds_mc == at_idx).astype(float)
        try:
            p_at, r_at, _ = precision_recall_curve(y_test_bin_for_at, scores_at)
            ap_at = average_precision_score(y_test_bin_for_at, scores_at)
            plt.plot(r_at, p_at, label=f'{at} (AP={ap_at:.3f})')
        except Exception as e:
            logger.warning("PR curve failed for %s: %s", at, e)
    plt.xlabel('Recall');
    plt.ylabel('Precision');
    plt.title('PR curves (binary + top attacks with positives in test)');
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pr_curves_combined.png'))
    logger.info("Saved PR curves to %s", os.path.join(output_dir, 'pr_curves_combined.png'))
    logger.info("RF metrics: %s", rf_metrics)
    logger.info("RF final metrics: %s", rf_final_metrics)
    logger.info("XGB (base) metrics: %s", xgb_metrics)
    logger.info("XGB (final) metrics: %s", xgb_final_metrics)
    logger.info("MLP metrics: %s", mlp_metrics)
    logger.info("MLP final metrics: %s", mlp_final_metrics)
    logger.info("EEC metrics: %s", eec_metrics)
    logger.info("SVM metrics: %s", svm_metrics)
    logger.info("Logistic Regression metrics: %s", logreg_metrics)
    logger.info("Naive Bayes metrics: %s", nb_metrics)
    logger.info("Decision Tree metrics: %s", dt_metrics)
    logger.info("Decision Tree final metrics: %s", dt_final_metrics)
    logger.info("KNN metrics: %s", knn_metrics)
    logger.info("CatBoost metrics: %s", catboost_metrics)
    logger.info("CatBoost final metrics: %s", catboost_final_metrics)
    logger.info("AdaBoost metrics: %s", adaboost_metrics)
    logger.info("AdaBoost final metrics: %s", adaboost_final_metrics)
    logger.info("LSTM metrics: %s", lstm_metrics)
    logger.info("Attention-LSTM metrics: %s", att_lstm_metrics)
    logger.info("CNN metrics: %s", cnn_metrics)
    logger.info("LightGBM metrics: %s", lightgbm_metrics)
    logger.info("LightGBM final metrics: %s", lightgbm_final_metrics)
    logger.info("PatchTST metrics: %s", patchtst_metrics)
    logger.info("Stacked meta F1 (train->test): %.4f", stacked_f1)
    try:
        logger.info("Weighted ensemble (holdout-tuned) F1: %.4f", avg_f1)
    except Exception:
        pass
    logger.info("Done.")
    def _safe_list(obj):
        try:
            return list(obj)
        except Exception:
            return []
    def save_model_metadata(model_obj, name, feature_names, output_dir=output_dir, scaler_obj=None,
                            label_encoder_obj=None, extra=None):
        meta = {}
        meta['model_name'] = name
        meta['saved_at_utc'] = datetime.utcnow().isoformat() + "Z"
        meta['feature_names'] = [str(f) for f in feature_names] if feature_names is not None else None
        meta['expected_n_features'] = int(len(feature_names)) if feature_names is not None else None
        try:
            if hasattr(model_obj, 'classes_'):
                meta['classes'] = [str(x) for x in list(getattr(model_obj, 'classes_'))]
            elif hasattr(model_obj, 'n_classes_') and getattr(model_obj, 'n_classes_', None) is not None:
                meta['classes'] = int(getattr(model_obj, 'n_classes_'))
        except Exception:
            meta['classes'] = None
        try:
            if hasattr(model_obj, "get_booster"):
                booster = model_obj.get_booster()
                fns = getattr(booster, "feature_names", None)
                if fns:
                    meta['booster_feature_names'] = [str(x) for x in fns]
        except Exception:
            pass
        if scaler_obj is not None:
            try:
                meta['scaler'] = {
                    'type': scaler_obj.__class__.__name__,
                    'mean': getattr(scaler_obj, 'mean_', None).tolist() if getattr(scaler_obj, 'mean_',
                                                                                   None) is not None else None,
                    'scale': getattr(scaler_obj, 'scale_', None).tolist() if getattr(scaler_obj, 'scale_',
                                                                                     None) is not None else None,
                }
            except Exception:
                meta['scaler'] = {'type': scaler_obj.__class__.__name__}
        if label_encoder_obj is not None:
            try:
                meta['label_encoder_classes'] = [str(x) for x in list(getattr(label_encoder_obj, 'classes_', []))]
            except Exception:
                meta['label_encoder_classes'] = None
        if extra:
            meta['extra'] = extra
        try:
            if hasattr(model_obj, 'input_shape'):
                meta['keras_input_shape'] = str(getattr(model_obj, 'input_shape'))
            elif hasattr(model_obj, 'inputs'):
                try:
                    shapes = [inp.shape.as_list() for inp in model_obj.inputs]
                    meta['keras_input_shape'] = shapes
                except Exception:
                    meta['keras_input_shape'] = None
        except Exception:
            pass
        try:
            meta_path = os.path.join(output_dir, f"{name}.meta.json")
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2, ensure_ascii=False)
            logger.info("Saved model metadata: %s", meta_path)
        except Exception as e:
            logger.warning("Failed to save model metadata for %s: %s", name, e)
        return meta
    try:
        save_model_metadata(rf, "rf", feature_names, output_dir, scaler_obj=scaler, label_encoder_obj=label_encoder)
        save_model_metadata(rf_final, "rf_final", [feature_names[i] for i in idxs], output_dir, scaler_obj=scaler, label_encoder_obj=label_encoder, extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(xgb, "xgb_base", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        topk_feature_names = [feature_names[i] for i in idxs]
        save_model_metadata(xgb_final, "xgb_final",
                            topk_feature_names, output_dir,
                            scaler_obj=scaler, label_encoder_obj=label_encoder,
                            extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(mlp, "mlp_model", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(mlp_final, "mlp_final", topk_feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder, extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(eec, "eec", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(svm, "svm", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(logreg, "logreg", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(nb, "nb", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(dt, "dt", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(dt_final, "dt_final", topk_feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder, extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(knn, "knn", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(catboost, "catboost", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(catboost_final, "catboost_final", topk_feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder, extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(adaboost, "adaboost", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(adaboost_final, "adaboost_final", topk_feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder, extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(lstm, "lstm", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(att_lstm, "att_lstm", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(cnn, "cnn", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(lightgbm, "lightgbm", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        save_model_metadata(lightgbm_final, "lightgbm_final", topk_feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder, extra={'kept_feature_indices': list(idxs)})
        save_model_metadata(patchtst, "patchtst", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder)
        base_meta = []
        for nm, m, fi in base_models_with_feats:
            base_meta.append({'name': nm, 'feat_indices': None if fi is None else fi.tolist() if isinstance(fi, (
                np.ndarray, list)) else fi})
        save_model_metadata(meta, "meta_stack", feature_names, output_dir, scaler_obj=scaler,
                            label_encoder_obj=label_encoder, extra={'base_models': base_meta})
        for cname, model in binary_models.items():
            try:
                save_model_metadata(model, f"binary_xgb_{cname}", feature_names, output_dir, scaler_obj=scaler,
                                    label_encoder_obj=label_encoder,
                                    extra={'threshold': float(binary_thresholds.get(cname, 0.5))})
            except Exception:
                logger.warning("Failed to save binary metadata for %s", cname)
        if 'iso' in locals():
            save_model_metadata(iso, "isolation_forest_benign", feature_names, output_dir, scaler_obj=scaler)
        if 'ae' in locals() or os.path.exists(os.path.join(output_dir, "autoencoder_benign.keras")):
            save_model_metadata(None, "autoencoder_benign", feature_names, output_dir, scaler_obj=scaler,
                                extra={'input_dim': int(X_train_res.shape[1])})
    except Exception as e:
        logger.exception("Saving model metadata failed: %s", e)
    def load_all_model_metadata(models_dir=output_dir):
        meta_map = {}
        for fn in os.listdir(models_dir):
            if fn.endswith(".meta.json"):
                try:
                    path = os.path.join(models_dir, fn)
                    with open(path, "r", encoding="utf-8") as f:
                        md = json.load(f)
                    base = fn[:-len(".meta.json")]
                    meta_map[base] = md
                except Exception as e:
                    logger.warning("Failed to read meta file %s: %s", fn, e)
        return meta_map
    try:
        all_meta = load_all_model_metadata(output_dir)
        summary_path = os.path.join(output_dir, "models_metadata_index.json")
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(all_meta, sf, indent=2, ensure_ascii=False)
        logger.info("Saved aggregated models metadata to %s (contains %d entries)", summary_path, len(all_meta))
    except Exception as e:
        logger.warning("Failed to save aggregated metadata index: %s", e)