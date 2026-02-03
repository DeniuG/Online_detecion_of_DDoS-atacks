import os
import sys
sys.path.append('/app')
import threading
import time
import re
import pickle
import logging
import json
import math
from collections import Counter
from river import ensemble, preprocessing, metrics
from db_client import read_query
from perf_tests.time_utils import time_block
import numpy as np
# Логирование: локальный logger для online_model, не трогаем root logger
LOG_PATH = "/logs/online_model.log"
try:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
except Exception:
    # fallback если /logs недоступен
    os.makedirs("./logs", exist_ok=True)
    LOG_PATH = os.path.abspath("./logs/online_model.log")
logger = logging.getLogger("online_model")
logger.setLevel(logging.INFO)
# Настроим handler только один раз
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    try:
        fh = logging.FileHandler(LOG_PATH)
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    except Exception as e:
        # если не удалось открыть файл — падаем back на StreamHandler
        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        sh.setFormatter(formatter)
        logger.addHandler(sh)
# Чтобы логи этого логгера не продвигались в root (и не дублировались в других файлах)
logger.propagate = False
def camel_to_snake(name: str) -> str:
    import re
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
    s2 = re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1)
    return s2.lower()
class OnlineModel:
    FEATURE_JSON = "/data_py/feature_names.json"
    TRAIN_SPLIT_PKL = "/data_py/train_test_split.pkl"
    def __init__(self, model_path="/models/river_model.pkl", config_path="config.json"):
        self.model_path = model_path
        base, _ = os.path.splitext(self.model_path)
        # meta-файл для хранения last_processed_id
        self._meta_path = base + "_meta.json"
        # ПУТЬ ДЛЯ processed WFIDs (фиксация, какие WFID уже обучались)
        self._processed_path = None
        try:
            cfg = self._load_config(config_path)
        except Exception:
            cfg = {"update_interval_sec": 60}
        self._processed_path = cfg.get("processed_wfids_path", base + "_processed_wfids.pkl")
        self.config = cfg
        self.update_interval = self.config.get("update_interval_sec", 60)
        # load feature names (trained)
        self.feature_names = self._load_feature_names()
        if not self.feature_names:
            # Default feature names если файлы не найдены, чтобы избежать пустого dict и warning
            self.feature_names = [
                'FlowCount', 'Pps', 'Bps', 'EntropySrcIP', 'EntropyDstIP',
                'TopUdpRatio', 'SynRatio', 'LogFlowCount', 'LogBps', 'LogPps', 'BytesPerPkt'
            ]
            logger.info("Using default feature names since no files found: %s", self.feature_names)
        else:
            logger.info("Feature names loaded: %s", self.feature_names)
        # build quick map for heuristics
        self.name_map = {}
        if self.feature_names:
            for trained in self.feature_names:
                self.name_map[camel_to_snake(trained)] = trained
                self.name_map[trained.lower()] = trained
        # Create explicit SRPClassifier instance and pipeline so we can always reference it if possible
        try:
            self.srp = ensemble.SRPClassifier(n_models=10, seed=42)
            self.model = preprocessing.StandardScaler() | self.srp
            logger.debug("Initialized fresh SRPClassifier and pipeline.")
        except Exception:
            # fallback in case ensemble.SRPClassifier signature changed or unavailable
            self.srp = None
            self.model = preprocessing.StandardScaler()
            logger.warning("Failed to initialize SRPClassifier at init; will try to extract from loaded model later.")
        # default metric and counter (will be restored from payload if present)
        self.metric = metrics.Accuracy()
        self.label_counter = Counter()
        # load saved model if exists
        if os.path.exists(self.model_path):
            try:
                self._load_model()
                logger.info("Loaded existing model file: %s", self.model_path)
            except Exception:
                logger.exception("Failed loading model file; using fresh model.")
        else:
            logger.info("No persisted model found; using fresh model object.")
        # load meta (last processed id)
        self._load_meta()
        # load (или инициализировать) processed_wfids — обязательно, чтобы избежать AttributeError
        try:
            self._load_processed_wfids()
        except Exception:
            # на всякий случай гарантия, что атрибут существует
            self.processed_wfids = set()
    # --------------------- SRP extraction helpers (robust) ---------------------
    def _is_srp_candidate(self, obj):
        """Quick heuristic: is this object likely to be an SRPClassifier-like object?"""
        try:
            # exact isinstance may fail if class object differs between environments
            name = getattr(obj.__class__, "__name__", "").lower()
            module = getattr(obj.__class__, "__module__", "")
            if "srp" in name or "srpclassifier" in name:
                return True
            # duck-typing: SRPClassifier typically has attribute `models` (list of trees) and methods predict_one/predict_proba_one
            if hasattr(obj, "models") and (hasattr(obj, "predict_one") or hasattr(obj, "predict_proba_one")):
                return True
            # some river ensembles may store trees with attribute _root
            if hasattr(obj, "models"):
                for m in getattr(obj, "models") or []:
                    if hasattr(m, "_root"):
                        return True
            # fallback: module path contains 'river' or 'ensemble'
            if "river" in module or "ensemble" in module:
                # but require that it seems classifier-like
                if hasattr(obj, "predict_one") or hasattr(obj, "predict_proba_one"):
                    return True
        except Exception:
            pass
        return False
    def _extract_srpclassifier(self, obj, _seen=None):
        """
        Рекурсивно ищет и возвращает объект похожий на SRPClassifier в структуре obj,
        либо None, если не найден. Защищаемся от циклических ссылок через _seen.
        """
        try:
            if _seen is None:
                _seen = set()
            oid = id(obj)
            if oid in _seen:
                return None
            _seen.add(oid)
        except Exception:
            pass
        # direct candidate
        try:
            if self._is_srp_candidate(obj):
                return obj
        except Exception:
            pass
        # common attribute patterns
        # 1) pipeline-like: .steps (list of tuples)
        steps = getattr(obj, "steps", None)
        if steps:
            try:
                for step in steps:
                    comp = step[1] if isinstance(step, (list, tuple)) and len(step) > 1 else step
                    res = self._extract_srpclassifier(comp, _seen)
                    if res:
                        return res
            except Exception:
                pass
        # 2) .transformers, .estimators (sklearn-like)
        for attr_name in ("transformers", "estimators"):
            comp_list = getattr(obj, attr_name, None)
            if comp_list:
                try:
                    for item in comp_list:
                        # item can be tuple (name, comp)
                        comp = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else item
                        res = self._extract_srpclassifier(comp, _seen)
                        if res:
                            return res
                except Exception:
                    pass
        # 3) models attribute (ensemble containers)
        models = getattr(obj, "models", None)
        if models:
            try:
                for m in (models if isinstance(models, (list, tuple)) else [models]):
                    res = self._extract_srpclassifier(m, _seen)
                    if res:
                        return res
            except Exception:
                pass
        # 4) common single-child attributes
        for attr in ("model", "classifier", "transformer", "estimator"):
            comp = getattr(obj, attr, None)
            if comp is not None:
                res = self._extract_srpclassifier(comp, _seen)
                if res:
                    return res
        # 5) try iterate over __dict__ values (last resort)
        try:
            if hasattr(obj, "__dict__"):
                for v in vars(obj).values():
                    res = self._extract_srpclassifier(v, _seen)
                    if res:
                        return res
        except Exception:
            pass
        return None
    def _get_srpclassifier(self):
        """
        Возвращает cached self.srp, либо пытается извлечь его из self.model.
        """
        try:
            if hasattr(self, "srp") and self.srp is not None:
                # validate it's still SRP-like
                if self._is_srp_candidate(self.srp):
                    return self.srp
        except Exception:
            pass
        try:
            found = self._extract_srpclassifier(self.model)
            if found is not None:
                self.srp = found
                logger.info("SRPClassifier extracted from model (class=%s module=%s).",
                            getattr(found.__class__, "__name__", "<unknown>"),
                            getattr(found.__class__, "__module__", "<unknown>"))
                return found
        except Exception:
            logger.debug("SRP extraction attempt failed", exc_info=True)
        logger.debug("SRPClassifier not found in model structure.")
        return None
    # --------------------- end SRP helpers ---------------------
    def _normalize_label(self, label):
        """
        Нормализует входную метку.
        """
        if label is None:
            return None
        try:
            s = str(label).strip()
            if s == "":
                return None
            try:
                f = float(s)
                if math.isfinite(f) and f >= 0 and f.is_integer():
                    s = str(int(f))
                else:
                    return None
            except ValueError:
                pass
            s = s.replace("-", "_").replace(" ", "_")
            s = re.sub(r"[^0-9A-Za-z_]", "", s)
            s = s.lower()
            if s == "string":
                return None
            if s in ("udplag", "udp_lag", "udp-lag"):
                return "udp_lag"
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
            if s in numeric_to_name:
                return numeric_to_name[s]
            if s.isdigit():
                logger.info("Unknown numeric label %s mapped to itself as string", s)
                return s
            return s
        except Exception:
            return None
    def _remap_model_classes(self):
        """
        Перемаппить или удалить классы в внутренних структурах модели (в статистиках деревьев).
        Если SRP не найден — попробовать применить remap к label_counter (fallback).
        """
        mapping = {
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
            "17": "webddos",
            "string": None,
        }
        classifier = self._get_srpclassifier()
        if classifier is None:
            # fallback: remap label_counter keys (useful if model internals can't be touched)
            try:
                if isinstance(self.label_counter, (dict, Counter)) and self.label_counter:
                    new_lc = Counter()
                    for k, v in dict(self.label_counter).items():
                        sk = str(k)
                        mk = mapping.get(sk, self._normalize_label(sk))
                        if mk is not None and mk != "string":
                            new_lc[mk] += int(v or 0)
                        # else: drop
                    self.label_counter = new_lc
                    logger.info("SRP not found: applied remap to label_counter fallback (keys now: %s)",
                                list(self.label_counter.keys())[:30])
                else:
                    logger.warning("Cannot find SRPClassifier for remap and label_counter empty.")
            except Exception:
                logger.exception("Fallback remap to label_counter failed.")
            return
        # If we have a classifier-like object, iterate its internal internal trees
        for clf in getattr(classifier, "models", [classifier]):
            if getattr(clf, "_root", None) is None:
                continue
            def recurse(node):
                if node is None:
                    return
                if hasattr(node, "_stats") and isinstance(node._stats, (dict, Counter)):
                    new_stats = Counter()
                    for k, v in list(node._stats.items()):
                        sk = str(k)
                        mk = mapping.get(sk, self._normalize_label(sk))
                        if mk is not None and mk != "string":
                            new_stats[mk] += v
                        # else: удаляем
                    node._stats = new_stats
                if hasattr(node, "children") and isinstance(node.children, dict):
                    for child in node.children.values():
                        recurse(child)
            recurse(clf._root)
        logger.info("Remapped/removed classes in model trees (e.g., numerics to names, removed 'string')")
    def get_classes(self):
        """
        Collect unique class names from all tree stats in the model.
        Fallback: return keys from label_counter if model trees empty / SRP not found.
        """
        classes = set()
        classifier = self._get_srpclassifier()
        if classifier is not None:
            for clf in getattr(classifier, "models", [classifier]):
                if getattr(clf, "_root", None) is None:
                    continue
                def recurse(node):
                    if node is None:
                        return
                    if hasattr(node, "_stats") and node._stats:
                        classes.update(str(k) for k in node._stats.keys() if str(k) != "string")
                    if hasattr(node, "children") and isinstance(node.children, dict):
                        for child in node.children.values():
                            recurse(child)
                recurse(clf._root)
        if not classes:
            # fallback: use label_counter keys
            try:
                if isinstance(self.label_counter, (dict, Counter)) and len(self.label_counter) > 0:
                    classes = set(str(k) for k in self.label_counter.keys() if str(k) != "string")
                    logger.debug("get_classes(): using label_counter keys as fallback (%d classes).", len(classes))
            except Exception:
                logger.debug("get_classes(): fallback to label_counter failed.", exc_info=True)
        if not classes:
            logger.debug("get_classes(): no classes discovered (SRP absent and label_counter empty).")
            return []
        # sort stable: numeric first
        return sorted(classes, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, x))
    def _load_feature_names(self):
        # try JSON
        try:
            if os.path.exists(self.FEATURE_JSON):
                with open(self.FEATURE_JSON, "r", encoding="utf-8") as f:
                    fn = json.load(f)
                if isinstance(fn, list) and len(fn) > 0:
                    return fn
        except Exception:
            logger.exception("Failed load feature_names.json")
        # fallback pickle
        try:
            if os.path.exists(self.TRAIN_SPLIT_PKL):
                with open(self.TRAIN_SPLIT_PKL, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, (list, tuple)) and len(data) >= 7:
                    feat = data[-1]
                    if isinstance(feat, list):
                        return feat
        except Exception:
            logger.exception("Failed load train_test_split.pkl")
        # No warning here anymore, since we set defaults in __init__
        return None
    def _derive_from_basic(self, x):
        """Compute common derived features from minimal inputs."""
        out = {}
        pps = x.get("pps") or x.get("Pps") or 0.0
        bps = x.get("bps") or x.get("Bps") or 0.0
        flow = x.get("flow_count") or x.get("FlowCount") or 0.0
        try:
            out["LogFlowCount"] = math.log1p(max(0.0, float(flow)))
        except Exception:
            out["LogFlowCount"] = 0.0
        try:
            out["LogBps"] = math.log1p(max(0.0, float(bps)))
        except Exception:
            out["LogBps"] = 0.0
        try:
            out["LogPps"] = math.log1p(max(0.0, float(pps)))
        except Exception:
            out["LogPps"] = 0.0
        try:
            out["BytesPerPkt"] = (float(bps) / float(pps)) if (pps and bps is not None and pps != 0) else 0.0
        except Exception:
            out["BytesPerPkt"] = 0.0
        return out
    def _to_feature_dict(self, x):
        feat = {}
        if self.feature_names:
            derived = self._derive_from_basic(x)
            for trained in self.feature_names:
                snake = camel_to_snake(trained)
                val = None
                if snake in x:
                    val = x.get(snake)
                elif trained in x:
                    val = x.get(trained)
                elif trained.lower() in x:
                    val = x.get(trained.lower())
                elif trained in derived:
                    val = derived.get(trained)
                elif snake in derived:
                    val = derived.get(snake)
                else:
                    val = derived.get(trained, None)
                try:
                    feat[trained] = float(val) if val is not None else 0.0
                except Exception:
                    feat[trained] = 0.0
        else:
            derived = self._derive_from_basic(x)
            for incoming, trained in self.name_map.items():
                v = x.get(incoming, None)
                if v is None:
                    v = derived.get(trained, derived.get(incoming, None))
                try:
                    feat[trained] = float(v) if v is not None else 0.0
                except Exception:
                    feat[trained] = 0.0
        return feat
    def _load_meta(self):
        try:
            if os.path.exists(self._meta_path):
                with open(self._meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.last_processed_id = int(data.get("last_processed_id", 0))
            else:
                self.last_processed_id = 0
            logger.info("Meta loaded: last_processed_id=%s (path=%s)", self.last_processed_id, self._meta_path)
        except Exception:
            logger.exception("Failed to load meta file, defaulting last_processed_id=0")
            self.last_processed_id = 0
    def _save_meta(self):
        try:
            os.makedirs(os.path.dirname(self._meta_path) or ".", exist_ok=True)
            tmp = self._meta_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"last_processed_id": int(self.last_processed_id)}, f)
            os.replace(tmp, self._meta_path)
            logger.debug("Meta saved: last_processed_id=%s -> %s", self.last_processed_id, self._meta_path)
        except Exception:
            logger.exception("Error saving meta file %s", self._meta_path)
    def _count_nonzero(self, feat):
        return sum(1 for v in feat.values() if v not in (0.0, 0, None) and (not (isinstance(v, float) and abs(v) < 1e-12)))
    def _to_float_dict(self, x_dict):
        clean = {}
        for k, v in x_dict.items():
            try:
                clean[k] = float(v)
            except (TypeError, ValueError):
                logger.warning(f"Non-numeric feature {k}={v}, replaced with 0.0")
                clean[k] = 0.0
        return clean
    def predict(self, x_dict):
        """
        Возвращает:
          - - predicted_label (str)
          - prob_predicted (float) -- вероятность предсказанного класса (как раньше)
          - prob_attack (float) -- агрегированная вероятность "attack" = 1 - P(benign)
        """
        try:
            # Проверим, является ли x_dict словарем
            if isinstance(x_dict, np.ndarray):
                logger.error("Expected a dictionary, but received a numpy ndarray.")
                raise TypeError("Expected a dictionary, but received a numpy ndarray.")
            incoming_keys = list(x_dict.keys()) if isinstance(x_dict, dict) else []
            # Если x_dict - это правильный словарь, продолжаем выполнение
            if time_block:
                with time_block("predict_full", wf_id=x_dict.get("wf_id", "unknown"),
                                model_version=os.getenv("MODEL_VERSION", "v1")):
                    with time_block("feature_build", wf_id=x_dict.get("wf_id", "unknown")):
                        feat = self._to_feature_dict(x_dict)
                    start = time.time()
                    y_pred = self.model.predict_one(feat)
                    try:
                        proba_dict = self.model.predict_proba_one(feat) or {}
                    except Exception:
                        proba_dict = {}
                    latency = time.time() - start
            else:
                feat = self._to_feature_dict(x_dict)
                start = time.time()
                y_pred = self.model.predict_one(feat)
                try:
                    proba_dict = self.model.predict_proba_one(feat) or {}
                except Exception:
                    proba_dict = {}
                latency = time.time() - start
            # Remap all keys to alphabetic names from meta.json, skip "string", sum if collisions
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
            new_proba = {}
            for k, v in proba_dict.items():
                sk = str(k)
                if sk.lower() == "string":
                    continue
                name = numeric_to_name.get(sk, sk) # Keep if already alphabetic/unknown
                new_proba[name] = new_proba.get(name, 0.0) + float(v)
            proba_dict = new_proba
            # Remap y_pred to alphabetic
            if y_pred is not None:
                sy = str(y_pred)
                if sy.lower() != "string":
                    y_pred = numeric_to_name.get(sy, sy)
                else:
                    y_pred = "benign" # Если "string", дефолтим на benign
            # normalize keys to strings for robust lookup
            map_str_keys = {str(k): float(v) for k, v in proba_dict.items() if str(k) != "string"} if proba_dict else {}
            # 1) probability of predicted class (as before)
            prob_predicted = 0.0
            try:
                if y_pred is not None and map_str_keys:
                    ykey = str(y_pred)
                    if ykey in map_str_keys:
                        prob_predicted = map_str_keys[ykey]
                    else:
                        prob_predicted = float(max(map_str_keys.values()))
                        logger.debug("Pred/proba key mismatch: y_pred=%s not in proba_dict_keys=%s (using max prob=%s)",
                                     y_pred, list(map_str_keys.keys()), prob_predicted)
                elif map_str_keys:
                    prob_predicted = float(max(map_str_keys.values()))
                else:
                    prob_predicted = 0.0
            except Exception:
                prob_predicted = 0.0
            # 2) aggregate probability of "attack"
            prob_benign = 0.0
            for k, v in map_str_keys.items():
                if k.strip().lower() == 'benign' or k == '0':
                    prob_benign = float(v)
                    break
            prob_attack = max(0.0, 1.0 - prob_benign) if map_str_keys else 0.0
            logger.info("PREDICT: incoming_keys=%s built_feat_keys=%d nonzero=%d sample_keys=%s",
                        incoming_keys, len(feat), self._count_nonzero(feat),
                        list(feat.keys())[:20])
            logger.debug("PROBA_DICT: %s", map_str_keys)
            logger.debug("Pred=%s, Prob_predicted=%.3f, Prob_attack=%.3f, Latency=%.5fs",
                         str(y_pred), prob_predicted, prob_attack, latency)
            # Возвращаем тройку: label, prob_predicted, prob_attack
            return str(y_pred) if y_pred is not None else "unknown", float(prob_predicted), float(prob_attack)
        except Exception:
            logger.exception("Prediction error")
            raise
    def learn(self, x_dict, y_true, wf_id=None):
        try:
            feat = self._to_feature_dict(x_dict)
            y_pred = self.model.predict_one(feat)
            if time_block:
                with time_block("model_learn_internal", wf_id=wf_id, model_version=os.getenv("MODEL_VERSION", "v1")):
                    # normalize label before learning
                    y_norm = self._normalize_label(y_true)
                    if y_norm is None or y_norm == "string":
                        logger.warning("learn(): received invalid/unknown label '%s' — skipping learn step",
                                       str(y_true))
                        return
                    self.model.learn_one(feat, y_norm)
                    try:
                        self.label_counter[y_norm] += 1
                    except Exception:
                        pass
                    try:
                        if y_pred is not None:
                            # metric.update expects original types seen during training; use normalized label
                            self.metric.update(y_norm, y_pred if self._normalize_label(
                                y_pred) is None else self._normalize_label(y_pred))
                    except Exception:
                        logger.debug("Metric update failed (incompatible types).")
            try:
                if y_pred is not None:
                    self.metric.update(y_true, y_pred)
            except Exception:
                logger.debug("Metric update failed (incompatible types).")
            logger.info("Learn step — true=%s, pred=%s, acc=%.4f; label_counts=%s",
                        str(y_true), str(y_pred), float(self.metric.get() or 0.0), dict(self.label_counter))
            # atomic model save
            try:
                # Save model asynchronously to avoid blocking inference/requests.
                threading.Thread(target=self._save_model, daemon=True).start()
            except Exception:
                logger.exception("Failed to spawn background model save thread")
            # если передан wf_id -> добавить в processed set и сохранить
            if wf_id is not None:
                try:
                    wf_id_int = int(wf_id)
                    if wf_id_int not in self.processed_wfids:
                        self.processed_wfids.add(wf_id_int)
                        try:
                            threading.Thread(target=self._save_processed_wfids, daemon=True).start()
                            logger.debug("Added WFID %s to processed_wfids and saved.", wf_id_int)
                        except Exception:
                            logger.exception("Failed to save processed_wfids after adding WFID=%s", wf_id_int)
                    # поддерживаем last_processed_id тоже
                    current = int(getattr(self, "last_processed_id", 0) or 0)
                    if wf_id_int > current:
                        self.last_processed_id = wf_id_int
                        try:
                            threading.Thread(target=self._save_meta, daemon=True).start()
                        except Exception:
                            logger.exception("Failed to save meta after updating last_processed_id in learn()")
                except Exception:
                    logger.exception("Invalid wf_id passed to learn: %s", wf_id)
        except Exception:
            logger.exception("Learning error")
            raise
    def _load_processed_wfids(self):
        try:
            if os.path.exists(self._processed_path):
                with open(self._processed_path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, (list, tuple, set)):
                    self.processed_wfids = set(data)
                else:
                    self.processed_wfids = set()
            else:
                self.processed_wfids = set()
            logger.info("Processed WFIDs loaded (%d entries) from %s", len(self.processed_wfids), self._processed_path)
        except Exception:
            logger.exception("Failed to load processed_wfids - starting with empty set")
            self.processed_wfids = set()
    def _save_processed_wfids(self):
        try:
            os.makedirs(os.path.dirname(self._processed_path) or ".", exist_ok=True)
            tmp = self._processed_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(self.processed_wfids, f)
            os.replace(tmp, self._processed_path)
            logger.debug("Processed WFIDs saved (%d entries) to %s", len(self.processed_wfids), self._processed_path)
        except Exception:
            logger.exception("Error saving processed_wfids to %s", self._processed_path)
    def _save_model(self):
        """
        Сохраняем единый payload с моделью и метаданными, чтобы восстановить label_counter/metric.
        Atomic: пишем во временный файл, затем os.replace.
        """
        try:
            os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
            tmp = self.model_path + ".tmp"
            payload = {
                "format_version": 1,
                "model": self.model,
                "label_counter": dict(self.label_counter),
                # Попытка сохранить metric (River metrics обычно сериализуемы)
                "metric": self.metric
            }
            with open(tmp, "wb") as f:
                pickle.dump(payload, f)
            os.replace(tmp, self.model_path)
            try:
                size = os.path.getsize(self.model_path)
                logger.info("Model saved to %s (atomic), size=%d bytes", self.model_path, size)
            except Exception:
                logger.info("Model saved to %s (atomic)", self.model_path)
        except Exception:
            logger.exception("Error saving model")
    def _load_model(self):
        """
        Загружаем либо старый pickle (прямо модель), либо payload dict с ключами model/label_counter/metric.
        """
        with open(self.model_path, "rb") as f:
            loaded = pickle.load(f)
        # backward compatibility: if plain model object
        if not isinstance(loaded, dict):
            self.model = loaded
            logger.info("Loaded legacy model object (no payload).")
            # Try to extract SRPClassifier for future operations
            try:
                self.srp = self._extract_srpclassifier(self.model)
                if self.srp is not None:
                    logger.info("Extracted SRPClassifier from legacy model (class=%s).",
                                getattr(self.srp.__class__, "__name__", "<unknown>"))
            except Exception:
                self.srp = None
            # restore label_counter may be absent in legacy, keep default
            self._remap_model_classes() # Применяем remap даже для legacy
            logger.info("Current classes in model: %s", self.get_classes())
            return
        # expected payload
        model = loaded.get("model")
        if model is not None:
            self.model = model
        else:
            raise ValueError("Model payload does not contain 'model' key")
        # restore label_counter (safely)
        lc = loaded.get("label_counter", {})
        try:
            if isinstance(lc, dict):
                # normalize keys from saved counter (backwards-compat)
                new_lc = {}
                for k, v in lc.items():
                    kn = self._normalize_label(k)
                    if kn is None or kn == "string":
                        continue
                    new_lc[kn] = new_lc.get(kn, 0) + int(v or 0)
                self.label_counter = Counter(new_lc)
            elif isinstance(lc, Counter):
                # normalize Counter keys too
                new_lc = {}
                for k, v in lc.items():
                    kn = self._normalize_label(k)
                    if kn is None or kn == "string":
                        continue
                    new_lc[kn] = new_lc.get(kn, 0) + int(v or 0)
                self.label_counter = Counter(new_lc)
            else:
                self.label_counter = Counter()
        except Exception:
            self.label_counter = Counter()
        # restore metric if present, otherwise create fresh metric
        try:
            metric = loaded.get("metric", None)
            if metric is not None:
                self.metric = metric
            else:
                # fallback: recreate same metric class if possible
                self.metric = metrics.Accuracy()
        except Exception:
            logger.exception("Failed to restore metric from payload; using fresh metrics.Accuracy()")
            self.metric = metrics.Accuracy()
        # Try to extract SRPClassifier for future operations
        try:
            self.srp = self._extract_srpclassifier(self.model)
            if self.srp is not None:
                logger.info("Extracted SRPClassifier from loaded payload (class=%s module=%s).",
                            getattr(self.srp.__class__, "__name__", "<unknown>"),
                            getattr(self.srp.__class__, "__module__", "<unknown>"))
        except Exception:
            self.srp = None
        # Применяем remap классов после загрузки модели (will fallback to label_counter if SRP absent)
        self._remap_model_classes()
        logger.info("Current classes in model: %s", self.get_classes())
        logger.info("Loaded model payload: label_counter_size=%d, metric=%s",
                    sum(self.label_counter.values()), type(self.metric).__name__)
    def _load_config(self, path):
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return {"update_interval_sec": 60}
    def _safe_read_query(self, query, max_retries=5, base_delay=5):
        for attempt in range(1, max_retries + 1):
            try:
                rows = read_query(query)
                return rows
            except Exception as e:
                text = str(e).lower()
                if "hyt00" in text or "timeout" in text or "timed out" in text or "timeout expired" in text:
                    delay = base_delay * attempt
                    logger.warning(f"SQL timeout (attempt {attempt}/{max_retries}), retry in {delay}s")
                    time.sleep(delay)
                    continue
                else:
                    logger.exception("Non-timeout SQL error")
                    raise
        logger.error(f"All {max_retries} SQL connection attempts failed.")
        return None
    def update_from_sql(self):
        logger.info("Checking for new labeled samples (LabelConfirmed and Label supported)... last_processed_id=%s",
                    self.last_processed_id)
        where_clause = ""
        if self.last_processed_id and self.last_processed_id > 0:
            where_clause = f" WHERE WindowFeaturesID > {int(self.last_processed_id)} "
        query = f"""
               SELECT WindowFeaturesID, FlowCount, Pps, Bps,
                      EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio,
                      Label, LabelConfirmed
               FROM WindowFeaturesExtended
               {where_clause}
               ORDER BY WindowFeaturesID ASC
           """
        rows = self._safe_read_query(query)
        if not rows:
            logger.info("No data found for online update.")
            return
        # diagnostics
        wfids_in_batch = [r.get("WindowFeaturesID") for r in rows if r.get("WindowFeaturesID") is not None]
        try:
            wfids_int = [int(w) for w in wfids_in_batch]
            batch_min = min(wfids_int) if wfids_int else None
            batch_max = max(wfids_int) if wfids_int else None
        except Exception:
            batch_min = batch_max = None
        logger.info("Batch fetched: total_rows=%d, min_wfid=%s, max_wfid=%s", len(rows), batch_min, batch_max)
        trained = 0
        skipped = 0
        max_seen_id = int(self.last_processed_id or 0)
        max_trained_id = None
        for row in rows:
            wf_id = row.get("WindowFeaturesID")
            if wf_id is None:
                logger.warning("Row without WindowFeaturesID encountered; skipping to avoid duplicate training.")
                skipped += 1
                continue
            try:
                wf_id_int = int(wf_id)
            except Exception:
                logger.warning("Non-integer WindowFeaturesID=%s, skipping", wf_id)
                skipped += 1
                continue
            if wf_id_int in self.processed_wfids:
                logger.debug("Skipping WFID %s (already processed)", wf_id_int)
                skipped += 1
                if wf_id_int > max_seen_id:
                    max_seen_id = wf_id_int
                continue
            try:
                x = dict(row)
                x.pop("WindowFeaturesID", None)
                x.pop("Label", None)
                x.pop("LabelConfirmed", None)
            except Exception:
                x = {
                    "FlowCount": row.get("FlowCount"),
                    "Pps": row.get("Pps"),
                    "Bps": row.get("Bps"),
                    "EntropySrcIP": row.get("EntropySrcIP"),
                    "EntropyDstIP": row.get("EntropyDstIP"),
                    "TopUdpRatio": row.get("TopUdpRatio"),
                    "SynRatio": row.get("SynRatio"),
                }
            raw_label = row.get("Label")
            raw_confirmed = row.get("LabelConfirmed")
            confirmed = None
            if raw_confirmed in (True, 1, '1', 'true', 'True', 'yes', 'YES'):
                confirmed = raw_label
            elif raw_confirmed is not None and str(raw_confirmed).strip() not in ("", "NULL"):
                confirmed = raw_confirmed
            label = raw_label
            learned = False
            if confirmed is not None and confirmed != "" and confirmed != "string":
                try:
                    self.learn(x, confirmed, wf_id=wf_id_int)
                    trained += 1
                    learned = True
                    logger.debug("Learned from confirmed WFID=%s label=%s", wf_id_int, confirmed)
                except Exception:
                    logger.exception("Failed to learn from confirmed sample WFID=%s", wf_id_int)
            elif label is not None and label != "" and label != "string":
                try:
                    self.learn(x, label, wf_id=wf_id_int)
                    trained += 1
                    learned = True
                    logger.debug("Learned from label WFID=%s label=%s", wf_id_int, label)
                except Exception:
                    logger.exception("Failed to learn from label sample WFID=%s", wf_id_int)
            if wf_id_int > max_seen_id:
                max_seen_id = wf_id_int
            if learned:
                if max_trained_id is None or wf_id_int > max_trained_id:
                    max_trained_id = wf_id_int
        try:
            if max_trained_id and int(max_trained_id) > int(self.last_processed_id or 0):
                self.last_processed_id = int(max_trained_id)
                self._save_meta()
        except Exception:
            logger.exception("Failed to update last_processed_id/meta after processing.")
        logger.info(
            "Online update done — trained=%d skipped=%d (already processed) acc=%.4f new_last_processed_id=%s (batch_max=%s)",
            trained, skipped, self.metric.get() if hasattr(self.metric, "get") else float("nan"),
            self.last_processed_id, batch_max)
    def run_update_loop(self):
        logger.info(f"MODEL_UPDATE_INTERVAL = {self.update_interval} сек.")
        logger.info("Background model update loop started.")
        while True:
            try:
                self.update_from_sql()
            except Exception:
                logger.exception("Ошибка в background_update_loop")
            time.sleep(self.update_interval)
if __name__ == "__main__":
    om = OnlineModel()
    om.update_from_sql()