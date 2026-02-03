import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, \
    precision_recall_curve
from sklearn.preprocessing import label_binarize
import pickle
from tensorflow.keras.models import load_model
import tensorflow as tf
import logging
from datetime import datetime


# Определение focal_loss (из исходного кода)
def focal_loss(y_true, y_pred):
    gamma = 2.0
    alpha = 0.25
    y_true = tf.cast(y_true, tf.int32)
    y_true_one = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])
    prob = tf.reduce_sum(y_true_one * y_pred, axis=-1)
    loss_val = -alpha * (1 - prob) ** gamma * tf.math.log(tf.clip_by_value(prob, 1e-9, 1.0))
    return tf.reduce_mean(loss_val)


# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def analyze_models(output_dir, split_obj_path=None):
    """
    Анализирует модели из output_dir, генерирует сравнительные графики и отчет.

    :param output_dir: Директория с сохраненными моделями и метаданными.
    :param split_obj_path: Опционально, путь к pickle с split_obj для пересчета метрик (если нужно).
    """
    # Создаем директорию для графиков
    plots_dir = os.path.join(output_dir, 'analysis_plots')
    os.makedirs(plots_dir, exist_ok=True)

    # Загружаем агрегированный индекс метаданных
    summary_path = os.path.join(output_dir, "models_metadata_index.json")
    if not os.path.exists(summary_path):
        logger.error(f"Файл {summary_path} не найден. Запустите исходную программу сначала.")
        return

    with open(summary_path, 'r', encoding='utf-8') as f:
        all_meta = json.load(f)

    # Собираем метрики в DataFrame
    metrics_data = []
    for model_name, meta in all_meta.items():
        if 'config' in meta and 'metrics' in meta['config']:
            metrics = meta['config']['metrics']
            if isinstance(metrics, dict):
                metrics['model'] = model_name
                metrics_data.append(metrics)

    if not metrics_data:
        logger.warning("Метрики не найдены в метаданных. Попытка загрузить модели и пересчитать.")
        metrics_data = recalculate_metrics(output_dir, split_obj_path)

    df_metrics = pd.DataFrame(metrics_data)
    if df_metrics.empty:
        logger.error("Нет метрик для анализа.")
        return

    # Устанавливаем индекс по моделям
    df_metrics.set_index('model', inplace=True)

    # Логируем сводку
    logger.info("Сводка метрик:\n%s", df_metrics.to_string())

    # Вычисляем средние и лучшую модель
    avg_metrics = df_metrics.mean(numeric_only=True)
    best_model = df_metrics['F1'].idxmax() if 'F1' in df_metrics.columns else "N/A"
    logger.info("Средние метрики: %s", avg_metrics.to_dict())
    logger.info("Лучшая модель по F1: %s (F1=%.4f)", best_model,
                df_metrics.loc[best_model, 'F1'] if 'F1' in df_metrics.columns else 0)

    # Добавляем графики для каждой модели: бар метрик
    metrics_cols = ['Precision', 'Recall', 'F1', 'AUC_PR', 'AUC_ROC']
    valid_cols = [col for col in metrics_cols if col in df_metrics.columns]
    for model in df_metrics.index:
        plt.figure(figsize=(8, 5))
        df_metrics.loc[model, valid_cols].plot(kind='bar', color='skyblue')
        plt.title(f'Metrics for {model}')
        plt.ylabel('Value')
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f'{model}_metrics_bar.png'))
        logger.info("Сохранен график: %s_metrics_bar.png", model)
        plt.close()

    # График 1: Бар-чарт для F1-score
    if 'F1' in df_metrics.columns:
        plt.figure(figsize=(12, 6))
        df_metrics['F1'].sort_values(ascending=False).plot(kind='bar')
        plt.title('Сравнение F1-score по моделям')
        plt.ylabel('F1-score (macro)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'f1_comparison_bar.png'))
        logger.info("Сохранен график: f1_comparison_bar.png")

    # График 2: Линейный график для AUC_ROC и AUC_PR (топ-10 моделей)
    top_models = df_metrics.sort_values('F1', ascending=False).head(
        10).index if 'F1' in df_metrics.columns else df_metrics.index
    if all(col in df_metrics.columns for col in ['AUC_ROC', 'AUC_PR']):
        plt.figure(figsize=(12, 6))
        for col in ['AUC_ROC', 'AUC_PR']:
            plt.plot(top_models, df_metrics.loc[top_models, col], marker='o', label=col)
        plt.title('Сравнение AUC_ROC и AUC_PR для топ-моделей')
        plt.ylabel('Значение AUC')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'auc_comparison_line.png'))
        logger.info("Сохранен график: auc_comparison_line.png")

    # График 3: Тепловая карта корреляции метрик
    if len(df_metrics.columns) > 1:
        corr = df_metrics.corr(numeric_only=True)
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Корреляция метрик между моделями')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'metrics_heatmap.png'))
        logger.info("Сохранен график: metrics_heatmap.png")

    # График 4: Scatter-plot Precision vs Recall
    if all(col in df_metrics.columns for col in ['Precision', 'Recall']):
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df_metrics, x='Precision', y='Recall', hue=df_metrics.index, s=100)
        plt.title('Precision vs Recall по моделям')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'precision_vs_recall_scatter.png'))
        logger.info("Сохранен график: precision_vs_recall_scatter.png")

    # Добавляем дополнительный сравнительный график: групповой бар для всех метрик
    if len(valid_cols) > 0:
        plt.figure(figsize=(15, 8))
        df_metrics[valid_cols].plot(kind='bar', figsize=(15, 8))
        plt.title('All Metrics Comparison Across Models')
        plt.ylabel('Value')
        plt.xticks(rotation=45, ha='right')
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'all_metrics_comparison_bar.png'))
        logger.info("Сохранен график: all_metrics_comparison_bar.png")

    # Сравнение base и final версий (если есть пары)
    paired_models = {}
    for model in df_metrics.index:
        if '_final' in model:
            base_name = model.replace('_final', '')
            if base_name in df_metrics.index:
                paired_models[base_name] = (df_metrics.loc[base_name], df_metrics.loc[model])

    if paired_models:
        for base_name, (base_metrics, final_metrics) in paired_models.items():
            plt.figure(figsize=(8, 5))
            metrics_to_compare = ['Precision', 'Recall', 'F1', 'AUC_PR', 'AUC_ROC']
            valid_metrics = [m for m in metrics_to_compare if m in base_metrics and m in final_metrics]
            if valid_metrics:
                x = np.arange(len(valid_metrics))
                width = 0.35
                plt.bar(x - width / 2, base_metrics[valid_metrics], width, label='Base')
                plt.bar(x + width / 2, final_metrics[valid_metrics], width, label='Final')
                plt.xticks(x, valid_metrics)
                plt.title(f'Сравнение base vs final для {base_name}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, f'{base_name}_base_vs_final_bar.png'))
                logger.info("Сохранен график: %s_base_vs_final_bar.png", base_name)

    # Если есть существующий PR-график, скопируем его в analysis_plots
    pr_path = os.path.join(output_dir, 'pr_curves_combined.png')
    if os.path.exists(pr_path):
        dest_pr = os.path.join(plots_dir, 'pr_curves_combined.png')
        with open(pr_path, 'rb') as src, open(dest_pr, 'wb') as dst:
            dst.write(src.read())
        logger.info("Скопирован существующий PR-график в analysis_plots.")


def recalculate_metrics(output_dir, split_obj_path):
    """Пересчитывает метрики, если они отсутствуют (требует split_obj)."""
    if not split_obj_path or not os.path.exists(split_obj_path):
        logger.error("split_obj_path не указан или не существует. Нельзя пересчитать метрики.")
        return []

    with open(split_obj_path, 'rb') as f:
        split_obj = pickle.load(f)

    X_test_scaled = split_obj['X_test_scaled']
    y_test = split_obj['y_test']
    label_encoder = split_obj['label_encoder']
    n_classes = len(label_encoder.classes_)
    y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))

    # Загружаем top_feature_idxs, если существует
    top_idxs_path = os.path.join(output_dir, 'top_feature_idxs.pkl')
    idxs = None
    if os.path.exists(top_idxs_path):
        with open(top_idxs_path, 'rb') as f:
            idxs = pickle.load(f)
        logger.info("Загружены top_feature_idxs: %d фич", len(idxs))

    metrics_data = []
    per_class_f1_all = {}  # Для сравнительного heat map F1 per class

    for fn in os.listdir(output_dir):
        if not (fn.endswith('.pkl') or fn.endswith('.keras')):
            continue
        model_name = fn.split('.')[0]
        if any(keyword in model_name for keyword in
               ['binary', 'autoencoder', 'isolation', 'scaler', 'label_encoder', 'top_feature_idxs', 'train_test_split',
                'meta_stack']):
            logger.info("Пропуск не-классификатора или binary: %s", model_name)
            continue

        model_path = os.path.join(output_dir, fn)
        meta_path = model_path.replace('.pkl', '.meta.json').replace('.keras', '.meta.json')
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            classes = meta.get('classes', [])
            if classes and isinstance(classes, list) and len(classes) != n_classes:
                logger.info("Пропуск модели с несоответствующим n_classes (%d vs %d): %s", len(classes), n_classes,
                            model_name)
                continue

        try:
            if fn.endswith('.pkl'):
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                if isinstance(model, dict) and 'model' in model:
                    model = model['model']
                    logger.info("Извлечена модель из dict для %s", model_name)
            else:
                custom_objects = {'focal_loss': focal_loss, 'Custom>focal_loss': focal_loss}
                model = load_model(model_path, custom_objects=custom_objects)

            if not (hasattr(model, 'predict_proba') or hasattr(model, 'predict')):
                logger.warning("Нет predict/predict_proba для %s", model_name)
                continue

            # Выбор X
            if '_final' in model_name:
                if idxs is not None:
                    X_use = X_test_scaled[:, idxs]
                    logger.info("Использую top_features (%d) для _final модели: %s", len(idxs), model_name)
                else:
                    X_use = X_test_scaled
                    logger.warning("top_feature_idxs не найден, fallback на full features для %s", model_name)
            else:
                X_use = X_test_scaled

            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X_use)
            else:
                proba = model.predict(X_use)

            if proba.shape[1] != n_classes:
                logger.warning("Несоответствие классов в proba (%d vs %d) для %s — пропуск", proba.shape[1], n_classes,
                               model_name)
                continue

            pred = np.argmax(proba, axis=1)
            metrics = {
                'model': model_name,
                "Precision": precision_score(y_test, pred, average='macro', zero_division=0),
                "Recall": recall_score(y_test, pred, average='macro', zero_division=0),
                "F1": f1_score(y_test, pred, average='macro', zero_division=0),
                "AUC_PR": average_precision_score(y_test_bin, proba, average='macro'),
                "AUC_ROC": roc_auc_score(y_test, proba, multi_class='ovr')
            }
            metrics_data.append(metrics)
            logger.info("Пересчитаны метрики для %s: %s", model_name, metrics)

            # Per-class metrics
            precision_per_class = precision_score(y_test, pred, average=None, zero_division=0)
            recall_per_class = recall_score(y_test, pred, average=None, zero_division=0)
            f1_per_class = f1_score(y_test, pred, average=None, zero_division=0)

            if len(precision_per_class) == n_classes:
                df_per_class = pd.DataFrame({
                    'Class': label_encoder.classes_,
                    'Precision': precision_per_class,
                    'Recall': recall_per_class,
                    'F1': f1_per_class
                })

                # График для модели: grouped bar per class
                df_per_class.set_index('Class').plot(kind='bar', figsize=(12, 6))
                plt.title(f'Per-Class Metrics for {model_name}')
                plt.ylabel('Value')
                plt.xticks(rotation=45, ha='right')
                plt.legend(loc='upper right')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir + '/analysis_plots', f'{model_name}_per_class_bar.png'))
                logger.info("Сохранен per-class график: %s_per_class_bar.png", model_name)
                plt.close()

                # Per-class PR curves for the model
                plt.figure(figsize=(10, 8))
                avg_precision = 0
                for i in range(n_classes):
                    y_bin = y_test_bin[:, i]
                    if np.sum(y_bin) > 0:  # Skip if no positives
                        p, r, _ = precision_recall_curve(y_bin, proba[:, i])
                        ap = average_precision_score(y_bin, proba[:, i])
                        avg_precision += ap
                        plt.plot(r, p, label=f'{label_encoder.classes_[i]} (AP={ap:.2f})')
                avg_precision /= n_classes
                plt.plot([0, 1], [avg_precision, avg_precision], linestyle='--',
                         label=f'Macro Avg (AP={avg_precision:.2f})')
                plt.xlabel('Recall')
                plt.ylabel('Precision')
                plt.title(f'Precision-Recall Curves per Class for {model_name}')
                plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir + '/analysis_plots', f'{model_name}_pr_per_class.png'))
                logger.info("Сохранен PR per-class график: %s_pr_per_class.png", model_name)
                plt.close()

                # Collect for comparative heatmap
                per_class_f1_all[model_name] = f1_per_class

        except Exception as e:
            logger.warning("Не удалось загрузить/рассчитать для %s: %s", model_name, e)

    # Сравнительный per-class F1 heatmap
    if per_class_f1_all and len(per_class_f1_all) > 1:
        df_f1_per_class = pd.DataFrame(per_class_f1_all, index=label_encoder.classes_).T
        plt.figure(figsize=(12, 8))
        sns.heatmap(df_f1_per_class, annot=True, cmap='YlGnBu', fmt='.2f')
        plt.title('F1 per Class Across Models (Heatmap)')
        plt.ylabel('Models')
        plt.xlabel('Classes')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir + '/analysis_plots', 'f1_per_class_heatmap.png'))
        logger.info("Сохранен сравнительный per-class F1 heatmap: f1_per_class_heatmap.png")

    return metrics_data


# Пример использования: замените на реальные пути
if __name__ == "__main__":
    output_dir = "data_py"  # Укажите реальный путь
    split_obj_path = "data_py/train_test_split.pkl"  # Укажите реальный путь к split_obj.pkl
    analyze_models(output_dir, split_obj_path)