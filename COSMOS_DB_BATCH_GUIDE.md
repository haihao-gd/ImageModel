# Cosmos DB 批处理失败和幂等性解决方案

## 问题描述

在使用Cosmos DB进行批量操作时，常见问题包括：
1. **网络超时**导致批处理失败
2. **重复执行**导致数据不一致
3. **部分失败**后的恢复困难
4. **并发冲突**导致操作失败
5. **缺乏幂等性**保证

## 解决方案特性

### 🔄 幂等性保证
- **自动生成幂等键**: 基于操作类型、分区键和文档内容哈希
- **重复操作检测**: 自动识别并跳过已处理的操作
- **结果缓存**: 返回之前的操作结果，避免重复处理

### 🔁 智能重试机制
- **指数退避策略**: 逐渐增加重试间隔
- **错误分类**: 区分可重试和不可重试的错误
- **最大重试限制**: 避免无限重试

### 📊 批处理优化
- **分区键分组**: 按分区键组织操作以提高效率
- **并发控制**: 支持异步批处理
- **操作统计**: 详细的成功率和执行时间报告

## 使用方法

### 1. 基本设置
```python
from cosmos_db_idempotent_batch import IdempotentCosmosDBClient, BatchOperationBuilder

# 初始化客户端
client = IdempotentCosmosDBClient(
    connection_string="your_connection_string",
    database_name="your_database", 
    container_name="your_container"
)
```

### 2. 构建批处理操作
```python
builder = BatchOperationBuilder()

# 添加创建操作
builder.add_create(
    document={"id": "doc1", "name": "Document 1", "type": "banking"},
    partition_key="banking",
    idempotency_key="optional_custom_key"  # 可选的自定义幂等键
)

# 添加更新操作
builder.add_update(
    document={"id": "doc2", "name": "Updated Document", "type": "banking"},
    partition_key="banking"
)

# 添加插入或更新操作
builder.add_upsert(
    document={"id": "doc3", "name": "Document 3", "type": "banking"},
    partition_key="banking"
)

# 添加删除操作
builder.add_delete(
    document_id="doc4",
    partition_key="banking"
)

operations = builder.build()
```

### 3. 执行批处理
```python
# 执行批处理操作
result = await client.execute_batch_with_retry(operations)

# 检查结果
print(f"成功操作: {len(result.successful_operations)}")
print(f"失败操作: {len(result.failed_operations)}")
print(f"成功率: {result.success_rate:.2%}")
```

### 4. 处理失败操作
```python
# 重试失败的操作
if result.failed_operations:
    retry_operations = [op for op, _ in result.failed_operations]
    retry_result = await client.execute_batch_with_retry(retry_operations)
```

## 配置选项

### 重试配置
```python
client.max_retries = 3        # 最大重试次数
client.base_delay = 1.0       # 基础延迟（秒）
client.max_delay = 60.0       # 最大延迟（秒）
```

### 幂等性日志
- 幂等性记录自动存储在独立容器中
- 默认7天TTL自动清理
- 支持自定义幂等键和容器名

## 错误处理策略

### 可重试错误
- 网络超时 (408, 429, 503, 504)
- 服务器内部错误 (500, 502, 503)
- 速率限制错误 (429, 449)

### 不可重试错误  
- 客户端错误 (400, 401, 403, 404)
- 数据冲突错误 (409, 412)
- 语法错误 (400)

## 性能优化建议

### 1. 批处理大小
```python
# 建议每批100-1000个操作
batch_size = 500
for i in range(0, len(all_operations), batch_size):
    batch = all_operations[i:i + batch_size]
    result = await client.execute_batch_with_retry(batch)
```

### 2. 并发处理
```python
# 并发处理多个批次
import asyncio

async def process_batches(batches):
    tasks = [client.execute_batch_with_retry(batch) for batch in batches]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return results
```

### 3. 分区键优化
- 确保操作分布在多个分区键上
- 避免热分区问题
- 使用均匀分布的分区键

## 监控和日志

### 内置指标
- 操作成功率
- 执行时间
- 重试次数
- 错误分类统计

### 自定义监控
```python
# 添加自定义监控
class MonitoringClient(IdempotentCosmosDBClient):
    async def execute_batch_with_retry(self, operations):
        result = await super().execute_batch_with_retry(operations)
        
        # 发送指标到监控系统
        self.send_metrics({
            'success_rate': result.success_rate,
            'execution_time': result.execution_time,
            'total_operations': result.total_operations
        })
        
        return result
```

## 故障恢复

### 1. 检查点机制
```python
# 定期保存进度
checkpoint = {
    'processed_operations': len(result.successful_operations),
    'last_processed_key': last_operation.idempotency_key,
    'timestamp': datetime.utcnow()
}
```

### 2. 恢复策略
```python
# 从检查点恢复
remaining_operations = get_operations_after_checkpoint(checkpoint)
result = await client.execute_batch_with_retry(remaining_operations)
```

## 最佳实践

1. **始终使用幂等键**: 确保操作可以安全重试
2. **合理设置批次大小**: 平衡性能和内存使用
3. **监控失败率**: 及时发现和解决问题
4. **定期清理日志**: 管理幂等性日志的存储成本
5. **测试故障场景**: 验证重试和恢复逻辑

---

通过这个解决方案，您可以安全、高效地处理Cosmos DB批量操作，确保数据一致性和系统可靠性。
