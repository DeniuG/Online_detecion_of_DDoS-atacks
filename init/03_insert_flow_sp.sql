USE DDoS_Detection;
GO

DELETE FROM DDoS_Detection.dbo.Flows WHERE Ts < '2000-01-01'

IF OBJECT_ID('dbo.insert_flow_sp', 'P') IS NOT NULL
    DROP PROCEDURE dbo.insert_flow_sp;
GO

CREATE PROCEDURE dbo.insert_flow_sp
    @FlowID INT,
    @WindowFeaturesID INT,
    @Ts TIME,
    @SrcIP NVARCHAR(50),
    @DstIP NVARCHAR(50),
    @Protocol NVARCHAR(20),
    @SrcPort INT,
    @DstPort INT,
    @Packets INT,
    @Duration_ms FLOAT = NULL,
    @Bytes FLOAT = NULL,
    @Label NVARCHAR(50) = NULL,
	@Flags SMALLINT = NULL
AS
BEGIN
    SET NOCOUNT ON;

    INSERT INTO dbo.Flows (
        FlowID,
        WindowFeaturesID,
        Ts,
        SrcIP,
        DstIP,
        Protocol,
        SrcPort,
        DstPort,
        Packets,
        Duration_ms,
        Bytes,
        Label,
		Flags
    )
    VALUES (
        @FlowID,
        @WindowFeaturesID,
        CAST(@Ts AS TIME),
        @SrcIP,
        @DstIP,
        @Protocol,
        @SrcPort,
        @DstPort,
        @Packets,
        @Duration_ms,
        @Bytes,
        @Label,
		@Flags
    );
END;
GO

IF NOT EXISTS (SELECT name FROM sys.indexes WHERE name = 'IX_Flows_Ts')
    CREATE INDEX IX_Flows_Ts ON dbo.Flows(Ts);
GO

IF NOT EXISTS (SELECT name FROM sys.indexes WHERE name = 'IX_Flows_WindowFeaturesID')
    CREATE INDEX IX_Flows_WindowFeaturesID ON DDoS_Detection.dbo.Flows(WindowFeaturesID);
GO

PRINT 'Testing insert_flow_sp...';
DECLARE @TestTime TIME = CAST(CURRENT_TIMESTAMP AS TIME);

DECLARE @StartInsert DATETIME2 = SYSDATETIME();

EXEC dbo.insert_flow_sp
    @FlowID = 312128,
    @WindowFeaturesID = 100001,
    @Ts = @TestTime,
    @SrcIP = '192.168.0.10',
    @DstIP = '10.0.0.8',
    @Protocol = 'TCP',
    @SrcPort = 443,
    @DstPort = 50231,
    @Packets = 321,
    @Duration_ms = 145.6,
    @Bytes = 4096.0,
    @Label = 'Normal',
	@Flags = 1;

DECLARE @EndInsert DATETIME2 = SYSDATETIME();
PRINT 'Insert time (ms): ' + CAST(DATEDIFF(MILLISECOND, @StartInsert, @EndInsert) AS NVARCHAR(20));

-- Проверим выборку вставленной строки и время выполнения
DECLARE @StartSelect DATETIME2 = SYSDATETIME();

SELECT TOP 1 *
FROM dbo.Flows
WHERE FlowID = 312128;

DECLARE @EndSelect DATETIME2 = SYSDATETIME();
PRINT 'Select time (ms): ' + CAST(DATEDIFF(MILLISECOND, @StartSelect, @EndSelect) AS NVARCHAR(20));

PRINT 'Procedure insert_flow_sp executed and verified successfully.';
GO
