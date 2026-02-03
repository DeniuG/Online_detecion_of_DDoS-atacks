USE DDoS_Detection;
GO

-- Вставка в ModelVersions
INSERT INTO ModelVersions VALUES 
('model_v1.0', GETDATE(), 'Первая версия модели', '{"layers": 3, "threshold": 0.8}'),
('model_v1.1', DATEADD(day, -1, GETDATE()), 'Обновленная версия', '{"layers": 4, "threshold": 0.75}');

-- Вставка в WindowFeatures
INSERT INTO WindowFeatures VALUES 
(100001, DATEADD(minute, -10, GETDATE()), DATEADD(minute, -5, GETDATE()), 1000, 500.5, 1024.8, 2.1, 1.8, 0.3, 0.1, 'normal'),
(100002, DATEADD(minute, -5, GETDATE()), GETDATE(), 5000, 2500.7, 5120.2, 4.5, 3.2, 0.8, 0.7, 'attack');

-- Вставка в SystemMetrics
INSERT INTO SystemMetrics VALUES 
(200001, 'model_v1.0', GETDATE(), 45.5, 60.2, 1000.5, 12.3, 'Нормальная нагрузка'),
(200002, 'model_v1.1', DATEADD(minute, -5, GETDATE()), 85.7, 75.8, 5000.2, 45.6, 'Высокая нагрузка');

-- Вставка в Flows
INSERT INTO Flows VALUES 
(300001, 100001, DATEADD(minute, -8, GETDATE()), '192.168.1.1', '10.0.0.1', 'TCP', 80, 443, 10, 150.5, 'normal'),
(300002, 100002, DATEADD(minute, -3, GETDATE()), '192.168.1.100', '10.0.0.2', 'UDP', 53, 12345, 1000, 50.2, 'attack');

-- Вставка в Predictions
INSERT INTO Predictions VALUES 
(400001, 100001, GETDATE(), 'normal', 0.85, 0.92, 'normal', 15.5),
(400002, 100002, DATEADD(minute, -2, GETDATE()), 'attack', 0.93, 0.01, 'attack', 22.1);

-- Вставка в Alerts
INSERT INTO Alerts VALUES 
(500001, 400002, GETDATE(), 'high', 'Обнаружена DDoS атака', 0),
(500002, 400001, DATEADD(minute, -1, GETDATE()), 'low', 'Ложное срабатывание', 1);

-- Вставка в Feedback
INSERT INTO Feedback VALUES 
(600001, 400001, 500002, GETDATE(), 100001, 'normal', 'Корректное предсказание'),
(600002, 400002, 500001, DATEADD(minute, -30, GETDATE()), 100002, 'attack', 'Подтверждена атака');

-- Вставка в DriftEvents
INSERT INTO DriftEvents VALUES 
(700001, 'model_v1.0', DATEADD(hour, -2, GETDATE()), 'accuracy', 0.95, 0.82, 'Дрейф точности'),
(700002, 'model_v1.1', DATEADD(hour, -1, GETDATE()), 'latency', 15.2, 25.7, 'Рост задержки');

-- Вставка в ModelMetrics
INSERT INTO ModelMetrics VALUES 
(800001, 400001, 'model_v1.0', GETDATE(), 'test', 0.89, 0.85, 0.87, 0.91, 'Хорошие метрики'),
(800002, 400002, 'model_v1.1', DATEADD(hour, -1, GETDATE()), 'production', 0.92, 0.88, 0.90, 0.94, 'Улучшение');