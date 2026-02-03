USE DDoS_Detection;
GO

PRINT 'Starting mass insert test (10,000 rows)...';

DECLARE 
    @StartTime DATETIME2 = SYSDATETIME(),
    @i INT = 1,
    @count INT = 10000,
    @FlowID INT,
    @WindowFeaturesID INT = 100001,
    @Ts TIME,
    @SrcIP NVARCHAR(50),
    @DstIP NVARCHAR(50),
    @Protocol NVARCHAR(20),
    @SrcPort INT,
    @DstPort INT,
    @Packets INT,
    @Duration_ms FLOAT,
    @Bytes FLOAT,
    @Label NVARCHAR(50);

WHILE @i <= @count
BEGIN
    SET @FlowID = 400000 + @i;
    SET @Ts = CAST(CURRENT_TIMESTAMP AS TIME);
    SET @SrcIP = CONCAT('192.168.0.', @i % 255);
    SET @DstIP = CONCAT('10.0.0.', @i % 255);
    SET @Protocol = CASE WHEN @i % 2 = 0 THEN 'TCP' ELSE 'UDP' END;
    SET @SrcPort = 1000 + (@i % 50000);
    SET @DstPort = 2000 + (@i % 50000);
    SET @Packets = 100 + (@i % 900);
    SET @Duration_ms = 50 + (@i % 1000) * 0.5;
    SET @Bytes = 1024.0 + (@i % 4096);
    SET @Label = CASE WHEN @i % 5 = 0 THEN 'Attack' ELSE 'Normal' END;

    EXEC dbo.insert_flow_sp
        @FlowID = @FlowID,
        @WindowFeaturesID = @WindowFeaturesID,
        @Ts = @Ts,
        @SrcIP = @SrcIP,
        @DstIP = @DstIP,
        @Protocol = @Protocol,
        @SrcPort = @SrcPort,
        @DstPort = @DstPort,
        @Packets = @Packets,
        @Duration_ms = @Duration_ms,
        @Bytes = @Bytes,
        @Label = @Label;

    SET @i += 1;
END

DECLARE @EndTime DATETIME2 = SYSDATETIME();

DECLARE @TotalMs FLOAT = DATEDIFF(MILLISECOND, @StartTime, @EndTime);
DECLARE @AvgMs FLOAT = @TotalMs / @count;

PRINT '-----------------------------------------';
PRINT CONCAT('Total inserted: ', @count);
PRINT CONCAT('Total time (ms): ', @TotalMs);
PRINT CONCAT('Average per insert (ms): ', @AvgMs);
PRINT '-----------------------------------------';
GO
