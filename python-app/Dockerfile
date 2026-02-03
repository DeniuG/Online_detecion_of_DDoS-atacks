FROM nvidia/cuda:12.5.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# 1) Установка системных пакетов и Python 3.11
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
    ca-certificates curl gnupg2 apt-transport-https lsb-release wget \
    build-essential python3.11 python3.11-venv python3.11-distutils python3-pip \
    unixodbc unixodbc-dev gcc g++ \
 && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# 2) Установка python → python3.11
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 || true \
 && ln -sf /usr/bin/python3.11 /usr/bin/python

# 3) Upgrade pip
RUN python3.11 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# 4) Установка ODBC Driver
RUN mkdir -p /etc/apt/keyrings \
 && curl -sSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor > /etc/apt/keyrings/microsoft.gpg \
 && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/microsoft.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
      > /etc/apt/sources.list.d/mssql-release.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y msodbcsql18 \
 && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

WORKDIR /app

# 5) Копируем зависимости
COPY requirements.txt /app/
COPY wheels /app/wheels

# 6) Устанавливаем Python-зависимости без кеша
RUN python3.11 -m pip install --no-index --find-links=/app/wheels -r /app/requirements.txt --no-cache-dir

# 7) Копируем исходники
COPY db_client.py /app/
COPY /models/online_model.py /app/models/
COPY /models/utils.py /app/models/
COPY /models/models.py /app/models/
COPY /train_pipeline.py /app/
COPY /drift/detector.py /app/drift/
COPY /conformal/icp.py /app/conformal/
COPY insert_flows.py /app/
COPY aggregate_window_features.py /app/
COPY eda_flows_windowfeatures.py /app/
COPY /features/feature.py /app/features/
COPY analyze_baseline_models.py /app/
COPY prepare_windows.py /app/
COPY online_processor.py /app/
COPY adaptation_check.py /app/
COPY automated_streamer.py /app/
COPY streamer.py /app/
COPY 1.py /app/
COPY openset_experiments.py /app/
COPY /experiments/generate_baseline_reports.py /app/experiments/
COPY /experiments/online_no_drift.py /app/experiments/
COPY /experiments/drift_integration.py /app/experiments/
COPY /experiments/online_drift_conformal.py /app/experiments/
COPY inference_conformal.py /app/
COPY /experiments/zero_day/prepare_zero_day.py /app/experiments/zero_day/
COPY /experiments/zero_day/train_calibrate.py /app/experiments/zero_day/
COPY /experiments/zero_day/replay_csv_to_api.py /app/experiments/zero_day/
COPY /experiments/zero_day/eval_zero_day.py /app/experiments/zero_day/
COPY /experiments/zero_day/compose_scenario.py /app/experiments/zero_day/
COPY /experiments/zero_day/evaluate_scenarios.py /app/experiments/zero_day/
COPY /perf_tests/time_utils.py /app/perf_tests/
COPY /features/compute_window_features.py /app/features/
COPY alerts_api.py /app/
COPY retrain_manager.py /app/
COPY retrain_validate.py /app/
COPY start.sh /app/

# 8) Настройка CUDA окружения
ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# 9) Чистим слои, чтобы избежать утечек
RUN chmod +x /app/start.sh \
 && rm -rf /root/.cache/pip /tmp/* /var/tmp/*

# 10) Запуск
EXPOSE 8000 8001
CMD ["/app/start.sh"]