FROM grafana/grafana:latest

ENV GODEBUG=x509negativeserial=1
USER root

# копируем CA в системный store, чтобы ODBC/driver его видел
COPY ca.pem /etc/ssl/certs/sqlserver-ca.crt
RUN update-ca-certificates || true

# создаём обязательные директории provisioning (чтобы Grafana не логгировала ошибки отсутствия)
RUN mkdir -p /etc/grafana/provisioning/datasources \
             /etc/grafana/provisioning/dashboards \
             /etc/grafana/provisioning/plugins \
             /etc/grafana/provisioning/alerting

USER grafana
