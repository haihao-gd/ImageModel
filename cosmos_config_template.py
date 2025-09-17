# Cosmos DB 批处理配置文件
# 复制此文件为 config.py 并填入您的实际配置

# Cosmos DB 连接配置
COSMOS_DB_CONFIG = {
    "connection_string": "AccountEndpoint=https://your-account.documents.azure.com:443/;AccountKey=your-key;",
    "database_name": "banking_documents",
    "container_name": "processed_documents", 
    "idempotency_container_name": "batch_idempotency_log"
}

# 批处理配置
BATCH_CONFIG = {
    "max_retries": 3,              # 最大重试次数
    "base_delay": 1.0,             # 基础延迟（秒）
    "max_delay": 60.0,             # 最大延迟（秒）
    "batch_size": 100,             # 每批处理的操作数量
    "max_concurrent_batches": 5    # 最大并发批次数
}

# 幂等性配置
IDEMPOTENCY_CONFIG = {
    "ttl_days": 7,                 # 幂等性记录保存天数
    "auto_generate_keys": True,    # 自动生成幂等性键
    "key_prefix": "banking_doc"    # 幂等性键前缀
}

# 日志配置
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "enable_cosmos_logs": False    # 是否启用Cosmos DB SDK日志
}

# 监控配置
MONITORING_CONFIG = {
    "enable_metrics": True,        # 启用指标收集
    "metrics_interval": 60,        # 指标收集间隔（秒）
    "alert_threshold": 0.8         # 成功率告警阈值
}
