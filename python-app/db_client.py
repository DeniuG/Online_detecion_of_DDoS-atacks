# db_client.py
"""
Утилиты для подключения к MS SQL Server и выполнения запросов.
Поддерживает чтение (SELECT) и выполнение/массовую вставку (INSERT/UPDATE/DELETE).
Параметры подключения можно задать через переменные окружения:
  DB_DRIVER, DB_SERVER, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD, DB_ENCRYPT, DB_TRUST_CERT
Если переменные не заданы, используются значения по умолчанию из исходного скрипта.
"""

import os
import logging
from typing import List, Optional, Any
import pyodbc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def connect() -> pyodbc.Connection:
    """Создаёт и возвращает подключение к базе данных."""
    driver = os.getenv("DB_DRIVER", "ODBC Driver 18 for SQL Server")
    server = os.getenv("DB_SERVER", "sqlserver")
    port = os.getenv("DB_PORT", "1433")
    database = os.getenv("DB_NAME", "DDoS_Detection")
    user = os.getenv("DB_USER", "sa")
    password = os.getenv("DB_PASSWORD", "8h66xD.!9tYB.33")
    encrypt = os.getenv("DB_ENCRYPT", "yes")
    trust_cert = os.getenv("DB_TRUST_CERT", "yes")

    server_addr = f"{server},{port}" if port else server

    conn_str = (
        f"DRIVER={{{driver}}};"
        f"SERVER={server_addr};"
        f"DATABASE={database};"
        f"UID={user};"
        f"PWD={password};"
        f"Encrypt={encrypt};"
        f"TrustServerCertificate={trust_cert}"
    )

    return pyodbc.connect(conn_str, autocommit=False)

def read_query(sql: str, params: Optional[List[Any]] = None) -> List[dict]:
    """
    Выполнить SELECT-запрос и вернуть список словарей {column: value}.
    params — опциональные параметры для параметризованного запроса.
    """
    with connect() as conn:
        cursor = conn.cursor()
        if params:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)
        columns = [col[0] for col in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]

def execute(sql: str, params: Optional[Any] = None) -> None:
    """
    Выполнить DML/DDL-запрос.
    Если params — список кортежей, используется executemany для массовой вставки.
    """
    with connect() as conn:
        cursor = conn.cursor()
        if isinstance(params, list) and params and all(isinstance(p, (list, tuple)) for p in params):
            cursor.executemany(sql, params)
        elif params is not None:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)
        conn.commit()

if __name__ == "__main__":
    # Простой тест подключения — возвращает версию сервера.
    try:
        result = read_query("SELECT @@VERSION AS Version")
        if result:
            logger.info("SQL Server version: %s", result[0].get("Version"))
        else:
            logger.info("Запрос вернул пустой результат.")
    except Exception as e:
        logger.exception("Ошибка при тестовом подключении к БД: %s", e)
