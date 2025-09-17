"""
Cosmos DB 批处理失败和幂等性处理解决方案
解决批量操作中的重试、去重和一致性问题
"""

import asyncio
import hashlib
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import uuid
from azure.cosmos import CosmosClient, PartitionKey
from azure.cosmos.exceptions import CosmosResourceExistsError, CosmosResourceNotFoundError, CosmosHttpResponseError

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OperationType(Enum):
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    UPSERT = "upsert"

@dataclass
class BatchOperation:
    """批处理操作定义"""
    operation_type: OperationType
    document: Dict[str, Any]
    partition_key: str
    idempotency_key: Optional[str] = None
    retry_count: int = 0
    
    def __post_init__(self):
        if not self.idempotency_key:
            # 生成幂等性键
            self.idempotency_key = self._generate_idempotency_key()
    
    def _generate_idempotency_key(self) -> str:
        """基于文档内容生成幂等性键"""
        # 创建文档内容的哈希
        doc_str = json.dumps(self.document, sort_keys=True, ensure_ascii=False)
        content_hash = hashlib.sha256(doc_str.encode()).hexdigest()[:16]
        
        # 组合操作类型、分区键和内容哈希
        key_components = [
            self.operation_type.value,
            self.partition_key,
            content_hash
        ]
        return f"{'_'.join(key_components)}"

@dataclass
class BatchResult:
    """批处理结果"""
    successful_operations: List[BatchOperation]
    failed_operations: List[Tuple[BatchOperation, Exception]]
    total_operations: int
    success_rate: float
    execution_time: float

class IdempotentCosmosDBClient:
    """支持幂等性的Cosmos DB客户端"""
    
    def __init__(self, connection_string: str, database_name: str, 
                 container_name: str, idempotency_container_name: str = "idempotency_log"):
        self.client = CosmosClient.from_connection_string(connection_string)
        self.database = self.client.get_database_client(database_name)
        self.container = self.database.get_container_client(container_name)
        
        # 幂等性日志容器
        self.idempotency_container = self._ensure_idempotency_container(idempotency_container_name)
        
        # 重试配置
        self.max_retries = 3
        self.base_delay = 1.0  # 秒
        self.max_delay = 60.0  # 秒
        
    def _ensure_idempotency_container(self, container_name: str):
        """确保幂等性日志容器存在"""
        try:
            return self.database.create_container(
                id=container_name,
                partition_key=PartitionKey(path="/idempotency_key"),
                offer_throughput=400  # 低吞吐量，仅用于日志
            )
        except CosmosResourceExistsError:
            return self.database.get_container_client(container_name)
    
    async def is_operation_processed(self, idempotency_key: str) -> Tuple[bool, Optional[Dict]]:
        """检查操作是否已经处理过"""
        try:
            item = self.idempotency_container.read_item(
                item=idempotency_key,
                partition_key=idempotency_key
            )
            return True, item
        except CosmosResourceNotFoundError:
            return False, None
    
    async def record_operation(self, operation: BatchOperation, result: Dict[str, Any]):
        """记录已处理的操作"""
        idempotency_record = {
            "id": operation.idempotency_key,
            "idempotency_key": operation.idempotency_key,
            "operation_type": operation.operation_type.value,
            "partition_key": operation.partition_key,
            "document_id": operation.document.get("id"),
            "processed_at": datetime.utcnow().isoformat(),
            "result": result,
            "ttl": int((datetime.utcnow() + timedelta(days=7)).timestamp())  # 7天过期
        }
        
        try:
            self.idempotency_container.create_item(idempotency_record)
        except CosmosResourceExistsError:
            # 如果记录已存在，忽略（这本身就是幂等的）
            pass
    
    async def execute_single_operation(self, operation: BatchOperation) -> Tuple[bool, Any, Optional[Exception]]:
        """执行单个操作，支持幂等性"""
        # 检查是否已处理
        is_processed, existing_result = await self.is_operation_processed(operation.idempotency_key)
        if is_processed:
            logger.info(f"操作已处理，返回缓存结果: {operation.idempotency_key}")
            return True, existing_result.get("result"), None
        
        try:
            result = None
            
            if operation.operation_type == OperationType.CREATE:
                result = self.container.create_item(operation.document)
            elif operation.operation_type == OperationType.UPDATE:
                result = self.container.replace_item(
                    item=operation.document["id"],
                    body=operation.document
                )
            elif operation.operation_type == OperationType.DELETE:
                result = self.container.delete_item(
                    item=operation.document["id"],
                    partition_key=operation.partition_key
                )
            elif operation.operation_type == OperationType.UPSERT:
                result = self.container.upsert_item(operation.document)
            
            # 记录成功操作
            await self.record_operation(operation, {"status": "success", "result": str(result)})
            
            return True, result, None
            
        except Exception as e:
            logger.error(f"操作执行失败: {operation.idempotency_key}, 错误: {str(e)}")
            return False, None, e
    
    async def execute_batch_with_retry(self, operations: List[BatchOperation]) -> BatchResult:
        """执行批处理操作，支持重试和幂等性"""
        start_time = datetime.utcnow()
        successful_operations = []
        failed_operations = []
        
        # 按分区键分组操作以提高效率
        partitioned_operations = self._group_by_partition_key(operations)
        
        for partition_key, partition_operations in partitioned_operations.items():
            logger.info(f"处理分区 {partition_key} 的 {len(partition_operations)} 个操作")
            
            for operation in partition_operations:
                success, result, error = await self._execute_with_exponential_backoff(operation)
                
                if success:
                    successful_operations.append(operation)
                    logger.info(f"操作成功: {operation.idempotency_key}")
                else:
                    failed_operations.append((operation, error))
                    logger.error(f"操作最终失败: {operation.idempotency_key}, 错误: {str(error)}")
        
        end_time = datetime.utcnow()
        execution_time = (end_time - start_time).total_seconds()
        
        total_operations = len(operations)
        success_rate = len(successful_operations) / total_operations if total_operations > 0 else 0
        
        return BatchResult(
            successful_operations=successful_operations,
            failed_operations=failed_operations,
            total_operations=total_operations,
            success_rate=success_rate,
            execution_time=execution_time
        )
    
    async def _execute_with_exponential_backoff(self, operation: BatchOperation) -> Tuple[bool, Any, Optional[Exception]]:
        """使用指数退避策略执行操作"""
        last_exception = None
        
        for attempt in range(self.max_retries + 1):
            try:
                success, result, error = await self.execute_single_operation(operation)
                if success:
                    return True, result, None
                
                # 如果是不可重试的错误，直接返回
                if self._is_non_retryable_error(error):
                    return False, None, error
                
                last_exception = error
                
                # 如果不是最后一次尝试，等待后重试
                if attempt < self.max_retries:
                    delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                    logger.info(f"操作失败，{delay}秒后重试 (尝试 {attempt + 1}/{self.max_retries + 1})")
                    await asyncio.sleep(delay)
                
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries:
                    delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                    await asyncio.sleep(delay)
        
        return False, None, last_exception
    
    def _is_non_retryable_error(self, error: Exception) -> bool:
        """判断错误是否为不可重试的错误"""
        if isinstance(error, CosmosHttpResponseError):
            # 4xx 错误通常不应重试（除了 429 和 449）
            if 400 <= error.status_code < 500 and error.status_code not in [429, 449]:
                return True
        return False
    
    def _group_by_partition_key(self, operations: List[BatchOperation]) -> Dict[str, List[BatchOperation]]:
        """按分区键分组操作"""
        grouped = {}
        for operation in operations:
            if operation.partition_key not in grouped:
                grouped[operation.partition_key] = []
            grouped[operation.partition_key].append(operation)
        return grouped

class BatchOperationBuilder:
    """批处理操作构建器"""
    
    def __init__(self):
        self.operations = []
    
    def add_create(self, document: Dict[str, Any], partition_key: str, 
                  idempotency_key: Optional[str] = None) -> 'BatchOperationBuilder':
        """添加创建操作"""
        operation = BatchOperation(
            operation_type=OperationType.CREATE,
            document=document,
            partition_key=partition_key,
            idempotency_key=idempotency_key
        )
        self.operations.append(operation)
        return self
    
    def add_update(self, document: Dict[str, Any], partition_key: str,
                  idempotency_key: Optional[str] = None) -> 'BatchOperationBuilder':
        """添加更新操作"""
        operation = BatchOperation(
            operation_type=OperationType.UPDATE,
            document=document,
            partition_key=partition_key,
            idempotency_key=idempotency_key
        )
        self.operations.append(operation)
        return self
    
    def add_upsert(self, document: Dict[str, Any], partition_key: str,
                  idempotency_key: Optional[str] = None) -> 'BatchOperationBuilder':
        """添加插入或更新操作"""
        operation = BatchOperation(
            operation_type=OperationType.UPSERT,
            document=document,
            partition_key=partition_key,
            idempotency_key=idempotency_key
        )
        self.operations.append(operation)
        return self
    
    def add_delete(self, document_id: str, partition_key: str,
                  idempotency_key: Optional[str] = None) -> 'BatchOperationBuilder':
        """添加删除操作"""
        operation = BatchOperation(
            operation_type=OperationType.DELETE,
            document={"id": document_id},
            partition_key=partition_key,
            idempotency_key=idempotency_key
        )
        self.operations.append(operation)
        return self
    
    def build(self) -> List[BatchOperation]:
        """构建操作列表"""
        return self.operations.copy()
    
    def clear(self) -> 'BatchOperationBuilder':
        """清空操作列表"""
        self.operations.clear()
        return self

# 使用示例
async def example_usage():
    """使用示例"""
    
    # 初始化客户端
    connection_string = "your_cosmos_db_connection_string"
    client = IdempotentCosmosDBClient(
        connection_string=connection_string,
        database_name="your_database",
        container_name="your_container"
    )
    
    # 构建批处理操作
    builder = BatchOperationBuilder()
    
    # 添加多个操作
    operations = (builder
                 .add_create(
                     document={"id": str(uuid.uuid4()), "name": "Document 1", "type": "banking"},
                     partition_key="banking"
                 )
                 .add_upsert(
                     document={"id": str(uuid.uuid4()), "name": "Document 2", "type": "banking"},
                     partition_key="banking"
                 )
                 .add_update(
                     document={"id": "existing_doc_id", "name": "Updated Document", "type": "banking"},
                     partition_key="banking"
                 )
                 .build())
    
    # 执行批处理
    result = await client.execute_batch_with_retry(operations)
    
    # 输出结果
    print(f"批处理完成:")
    print(f"  成功操作: {len(result.successful_operations)}")
    print(f"  失败操作: {len(result.failed_operations)}")
    print(f"  成功率: {result.success_rate:.2%}")
    print(f"  执行时间: {result.execution_time:.2f}秒")
    
    # 处理失败的操作
    if result.failed_operations:
        print("\n失败的操作:")
        for operation, error in result.failed_operations:
            print(f"  - {operation.idempotency_key}: {str(error)}")

if __name__ == "__main__":
    # 运行示例
    asyncio.run(example_usage())
