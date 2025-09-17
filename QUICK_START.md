# 🚀 Cosmos DB 批处理快速开始指南

## 📋 概述

这个解决方案解决了Cosmos DB批处理中的关键问题：
- ✅ **幂等性保证** - 避免重复操作
- 🔄 **智能重试** - 自动处理临时故障  
- 📊 **批量优化** - 提高处理效率
- 🛡️ **错误处理** - 优雅的故障恢复

## 🔧 快速设置

### 1. 安装依赖
```bash
pip install azure-cosmos asyncio
```

### 2. 配置连接
复制 `cosmos_config_template.py` 为 `config.py`，填入您的配置：
```python
COSMOS_DB_CONFIG = {
    "connection_string": "您的Cosmos DB连接字符串",
    "database_name": "您的数据库名",
    "container_name": "您的容器名"
}
```

### 3. 基础使用
```python
from cosmos_db_idempotent_batch import IdempotentCosmosDBClient, BatchOperationBuilder
import asyncio

async def quick_example():
    # 初始化客户端
    client = IdempotentCosmosDBClient(
        connection_string="your_connection_string",
        database_name="your_db",
        container_name="your_container"
    )
    
    # 构建批处理操作
    builder = BatchOperationBuilder()
    operations = (builder
                 .add_create({"id": "doc1", "name": "Test"}, "partition1")
                 .add_upsert({"id": "doc2", "name": "Test2"}, "partition1")
                 .build())
    
    # 执行批处理
    result = await client.execute_batch_with_retry(operations)
    print(f"成功率: {result.success_rate:.2%}")

# 运行
asyncio.run(quick_example())
```

## 💡 使用场景

### 场景1: YOLO检测结果批量存储
```python
from banking_document_batch_example import BankingDocumentProcessor

# 处理检测结果
processor = BankingDocumentProcessor(cosmos_client)
report = await processor.process_image_detection_results(detection_results)
```

### 场景2: 大批量数据迁移
```python
# 分批处理大量数据
batch_size = 500
for i in range(0, len(all_documents), batch_size):
    batch = all_documents[i:i + batch_size]
    operations = [BatchOperation(...) for doc in batch]
    result = await client.execute_batch_with_retry(operations)
```

### 场景3: 定时数据同步
```python
# 定时同步，确保幂等性
sync_operations = build_sync_operations(external_data)
result = await client.execute_batch_with_retry(sync_operations)
```

## 🔍 故障排查

### 常见问题

**Q: 操作重复执行了怎么办？**
A: 使用幂等性键，相同的操作会被自动识别并跳过。

**Q: 批处理部分失败如何处理？**
A: 检查 `result.failed_operations` 并单独重试失败的操作。

**Q: 如何监控批处理性能？**
A: 使用 `result.success_rate` 和 `result.execution_time` 监控指标。

### 性能优化

1. **合理设置批次大小**
   ```python
   # 推荐 100-1000 个操作per批次
   batch_size = min(500, len(operations))
   ```

2. **使用并发处理**
   ```python
   # 并发处理多个分区
   tasks = [process_partition(partition) for partition in partitions]
   results = await asyncio.gather(*tasks)
   ```

3. **监控和调优**
   ```python
   # 监控重试率和执行时间
   if result.success_rate < 0.9:
       # 调整重试参数或检查网络
   ```

## 📊 监控指标

### 关键指标
- **成功率**: > 99%
- **平均执行时间**: < 10秒/批次
- **重试率**: < 5%
- **幂等命中率**: 监控重复操作

### 告警设置
- 成功率 < 95% 时告警
- 执行时间 > 60秒 时告警
- 重试率 > 10% 时告警

## 🛡️ 生产部署建议

### 1. 环境配置
```python
# 生产环境推荐配置
BATCH_CONFIG = {
    "max_retries": 5,
    "base_delay": 2.0,
    "max_delay": 300.0,
    "batch_size": 200
}
```

### 2. 监控集成
```python
# 集成Azure Application Insights
from applicationinsights import TelemetryClient
tc = TelemetryClient('your_instrumentation_key')
tc.track_metric('batch_success_rate', result.success_rate)
```

### 3. 日志管理
```python
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cosmos_batch.log'),
        logging.StreamHandler()
    ]
)
```

## 📚 更多资源

- 📖 完整文档: `COSMOS_DB_BATCH_GUIDE.md`
- 🔧 实现代码: `cosmos_db_idempotent_batch.py`
- 💼 示例项目: `banking_document_batch_example.py`
- ⚙️ 配置模板: `cosmos_config_template.py`

---
🎯 **开始使用**: 复制代码，修改配置，开始批处理！
