DROP DATABASE DDoS_Detection;
GO

CREATE DATABASE DDoS_Detection;
GO

USE DDoS_Detection;
GO

-- Таблица: ModelVersions
CREATE TABLE ModelVersions (
    ModelVersion NVARCHAR(50)PRIMARY KEY,
    CreatedAt DATETIME NOT NULL,
    Description NVARCHAR(255),
    ConfigJson NVARCHAR(MAX)
);

-- Таблица: SystemMetrics
CREATE TABLE SystemMetrics (
    SystemMetricsID INT IDENTITY(1,1) PRIMARY KEY,
    ModelVersion NVARCHAR(50) NOT NULL,
    Ts DATETIME NOT NULL,
    CpuUsage FLOAT,
    RamUsage FLOAT,
    Throughput FLOAT,
    LatencyAvg_ms FLOAT,
    Notes NVARCHAR(255),
    CONSTRAINT FK_SystemMetrics_ModelVersions FOREIGN KEY (ModelVersion)
        REFERENCES ModelVersions(ModelVersion)
);

-- Таблица: WindowFeatures
CREATE TABLE WindowFeatures (
    WindowFeaturesID INT IDENTITY(1,1) PRIMARY KEY,
    WindowStart DATETIME NOT NULL,
    WindowEnd DATETIME NOT NULL,
    FlowCount INT,
    Pps FLOAT,
    Bps FLOAT,
    EntropySrcIP FLOAT,
    EntropyDstIP FLOAT,
    TopUdpRatio FLOAT,
    SynRatio FLOAT,
    Label NVARCHAR(50)
);

-- Таблица: Flows
CREATE TABLE Flows (
    FlowID INT INT IDENTITY(1,1) PRIMARY KEY,
    WindowFeaturesID INT NOT NULL,
    Ts DATETIME2 NOT NULL,
    SrcIP NVARCHAR(50),
    DstIP NVARCHAR(50),
    Protocol NVARCHAR(20),
    SrcPort INT,
    DstPort INT,
    Packets INT,
    Duration_ms FLOAT,
    Label NVARCHAR(50),
	Bytes FLOAT,
	Flags SMALLINT,
    CONSTRAINT FK_Flows_WindowFeatures FOREIGN KEY (WindowFeaturesID)
        REFERENCES WindowFeatures(WindowFeaturesID)
);

-- Таблица: Predictions
CREATE TABLE Predictions (
    PredictionsID INT IDENTITY(1,1) PRIMARY KEY,
    WindowFeaturesID INT NOT NULL,
    Ts DATETIME NOT NULL,
    PredictionLabel NVARCHAR(50),
    PredictionProb FLOAT,
    ConformalPvalue FLOAT,
    FinalLabel NVARCHAR(50),
    Latency_ms FLOAT,
    CONSTRAINT FK_Predictions_WindowFeatures FOREIGN KEY (WindowFeaturesID)
        REFERENCES WindowFeatures(WindowFeaturesID)
);

-- Таблица: Alerts
CREATE TABLE Alerts (
    AlertID INT IDENTITY(1,1) PRIMARY KEY,
	WindowFeaturesID INT NOT NULL,
    PredictionsID INT NOT NULL,
    Ts DATETIME NOT NULL,
    Severity NVARCHAR(50),
    Message NVARCHAR(255),
    Handled BIT DEFAULT 0,
	CONSTRAINT FK_Alerts_WindowFeatures FOREIGN KEY (WindowFeaturesID)
        REFERENCES WindowFeatures(WindowFeaturesID),
    CONSTRAINT FK_Alerts_Predictions FOREIGN KEY (PredictionsID)
        REFERENCES Predictions(PredictionsID)
);

-- Таблица: Feedback
CREATE TABLE Feedback (
    FeedbackID INT IDENTITY(1,1) PRIMARY KEY,
    PredictionsID INT NOT NULL,
    AlertID INT NOT NULL,
    Ts DATETIME NOT NULL,
    UserID INT,
    FinalLabel NVARCHAR(50),
    Comment NVARCHAR(255),
    CONSTRAINT FK_Feedback_Predictions FOREIGN KEY (PredictionsID)
        REFERENCES Predictions(PredictionsID),
    CONSTRAINT FK_Feedback_Alerts FOREIGN KEY (AlertID)
        REFERENCES Alerts(AlertID)
);

-- Таблица: DriftEvents
CREATE TABLE DriftEvents (
    DriftID INT IDENTITY(1,1) PRIMARY KEY,
    ModelVersion NVARCHAR(50) NOT NULL,
    Ts DATETIME NOT NULL,
    MetricName NVARCHAR(50),
    OldValue FLOAT,
    NewValue FLOAT,
    Description NVARCHAR(255),
    CONSTRAINT FK_DriftEvents_ModelVersions FOREIGN KEY (ModelVersion)
        REFERENCES ModelVersions(ModelVersion)
);

-- Таблица: ModelMetrics
CREATE TABLE ModelMetrics (
    ModelMetricsID INT IDENTITY(1,1) PRIMARY KEY,
    PredictionsID INT NOT NULL,
    ModelVersion NVARCHAR(50) NOT NULL,
    Ts DATETIME NOT NULL,
    Scenario NVARCHAR(50),
    Precision FLOAT,
    Recall FLOAT,
    F1 FLOAT,
    AucPR FLOAT,
    Notes NVARCHAR(255),
    CONSTRAINT FK_ModelMetrics_Predictions FOREIGN KEY (PredictionsID)
        REFERENCES Predictions(PredictionsID),
    CONSTRAINT FK_ModelMetrics_ModelVersions FOREIGN KEY (ModelVersion)
        REFERENCES ModelVersions(ModelVersion)
);

-- Таблица: InferenceLog
CREATE TABLE dbo.InferenceLog (
    LogID INT IDENTITY(1,1) PRIMARY KEY,
    Timestamp DATETIME DEFAULT GETDATE(),
    WindowFeaturesID INT,
    Prediction NVARCHAR(50),
    InferenceTime FLOAT,
	Accuracy FLOAT NULL
);

-- Таблица: ModelRegistry
CREATE TABLE ModelRegistry (
    Version VARCHAR(100) PRIMARY KEY,
    ArtifactPath NVARCHAR(4000),
    Status VARCHAR(50),              -- candidate, canary, active, rejected, archived
    CreatedTs DATETIME2,
    PromotedTs DATETIME2 NULL,
    PreviousVersion VARCHAR(100) NULL,
    Notes NVARCHAR(2000) NULL
);