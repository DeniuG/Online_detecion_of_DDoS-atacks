USE DDoS_Detection;

-- собрать distinct значений (SQL Server / MS T-SQL syntax shown)
SELECT DISTINCT TOP(1000) Label
FROM WindowFeaturesExtended
ORDER BY Label;


