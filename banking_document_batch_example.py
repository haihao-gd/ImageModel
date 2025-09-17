"""
Cosmos DB 批处理实战示例
演示如何在实际银行文档处理中使用幂等批处理
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import List, Dict
from cosmos_db_idempotent_batch import IdempotentCosmosDBClient, BatchOperationBuilder

class BankingDocumentProcessor:
    """银行文档批处理器"""
    
    def __init__(self, cosmos_client: IdempotentCosmosDBClient):
        self.cosmos_client = cosmos_client
        self.processed_documents = []
        self.failed_documents = []
    
    async def process_image_detection_results(self, detection_results: List[Dict]) -> Dict:
        """处理YOLO图像检测结果并批量存储到Cosmos DB"""
        
        print(f"🔄 开始处理 {len(detection_results)} 个检测结果...")
        
        # 构建批处理操作
        builder = BatchOperationBuilder()
        
        for result in detection_results:
            # 为每个检测结果创建文档
            document = self._create_document_from_detection(result)
            
            # 添加到批处理操作
            builder.add_upsert(
                document=document,
                partition_key=document["document_type"],
                idempotency_key=f"detection_{result['image_path']}_{result['detection_id']}"
            )
            
            # 如果检测到多个对象，为每个对象创建记录
            for detection in result.get("detections", []):
                object_document = self._create_object_document(result, detection)
                builder.add_upsert(
                    document=object_document,
                    partition_key="detected_objects",
                    idempotency_key=f"object_{result['image_path']}_{detection['object_id']}"
                )
        
        # 执行批处理
        operations = builder.build()
        batch_result = await self.cosmos_client.execute_batch_with_retry(operations)
        
        # 生成处理报告
        report = self._generate_processing_report(batch_result, detection_results)
        
        return report
    
    def _create_document_from_detection(self, detection_result: Dict) -> Dict:
        """从检测结果创建Cosmos DB文档"""
        return {
            "id": str(uuid.uuid4()),
            "document_type": "banking_document",
            "image_path": detection_result["image_path"],
            "detection_id": detection_result["detection_id"],
            "processed_at": datetime.utcnow().isoformat(),
            "model_version": detection_result.get("model_version", "yolov8n"),
            "confidence_threshold": detection_result.get("confidence_threshold", 0.5),
            "total_detections": len(detection_result.get("detections", [])),
            "detections_summary": {
                "checks": len([d for d in detection_result.get("detections", []) if d["class"] == "check"]),
                "signatures": len([d for d in detection_result.get("detections", []) if d["class"] == "signature"]),
                "amounts": len([d for d in detection_result.get("detections", []) if d["class"] == "amount"]),
                "dates": len([d for d in detection_result.get("detections", []) if d["class"] == "date"])
            },
            "processing_metadata": {
                "image_size": detection_result.get("image_size"),
                "processing_time": detection_result.get("processing_time"),
                "created_by": "yolo_detection_pipeline",
                "ttl": 30 * 24 * 60 * 60  # 30天后自动删除
            }
        }
    
    def _create_object_document(self, detection_result: Dict, detection: Dict) -> Dict:
        """为单个检测对象创建文档"""
        return {
            "id": f"{detection_result['detection_id']}_{detection['object_id']}",
            "document_type": "detected_objects",
            "parent_document_id": detection_result["detection_id"],
            "image_path": detection_result["image_path"],
            "object_class": detection["class"],
            "confidence": detection["confidence"],
            "bounding_box": detection["bbox"],
            "coordinates": {
                "x": detection["bbox"]["x"],
                "y": detection["bbox"]["y"], 
                "width": detection["bbox"]["width"],
                "height": detection["bbox"]["height"]
            },
            "extracted_text": detection.get("extracted_text", ""),
            "validation_status": "pending",
            "created_at": datetime.utcnow().isoformat(),
            "metadata": {
                "detection_algorithm": "yolo",
                "post_processing": detection.get("post_processing", {}),
                "quality_score": detection.get("quality_score", 0.0)
            }
        }
    
    def _generate_processing_report(self, batch_result, original_results) -> Dict:
        """生成处理报告"""
        return {
            "processing_summary": {
                "total_images_processed": len(original_results),
                "successful_operations": len(batch_result.successful_operations),
                "failed_operations": len(batch_result.failed_operations),
                "success_rate": batch_result.success_rate,
                "execution_time": batch_result.execution_time
            },
            "operation_details": {
                "documents_created": len([op for op in batch_result.successful_operations 
                                        if op.document["document_type"] == "banking_document"]),
                "objects_created": len([op for op in batch_result.successful_operations 
                                      if op.document["document_type"] == "detected_objects"]),
            },
            "failed_operations": [
                {
                    "idempotency_key": op.idempotency_key,
                    "operation_type": op.operation_type.value,
                    "error": str(error),
                    "document_id": op.document.get("id")
                }
                for op, error in batch_result.failed_operations
            ],
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def retry_failed_operations(self, report: Dict) -> Dict:
        """重试失败的操作"""
        if not report["failed_operations"]:
            return {"message": "没有失败的操作需要重试"}
        
        print(f"🔄 重试 {len(report['failed_operations'])} 个失败的操作...")
        
        # 这里需要重新构建失败的操作
        # 在实际实现中，您可能需要从原始数据重新创建操作
        builder = BatchOperationBuilder()
        
        # 假设我们有原始数据可以重新创建操作
        # builder.add_operations_from_failed_report(report["failed_operations"])
        
        operations = builder.build()
        if operations:
            retry_result = await self.cosmos_client.execute_batch_with_retry(operations)
            return self._generate_processing_report(retry_result, [])
        
        return {"message": "无法重试，需要原始数据"}

async def example_banking_document_processing():
    """银行文档处理示例"""
    
    # 模拟YOLO检测结果
    detection_results = [
        {
            "image_path": "data/processed/8157196_1.jpg",
            "detection_id": f"det_{uuid.uuid4()}",
            "model_version": "yolov8n_banking",
            "confidence_threshold": 0.5,
            "processing_time": 2.3,
            "image_size": {"width": 640, "height": 640},
            "detections": [
                {
                    "object_id": "obj_1",
                    "class": "check",
                    "confidence": 0.92,
                    "bbox": {"x": 100, "y": 50, "width": 400, "height": 200},
                    "extracted_text": "Pay to the order of...",
                    "quality_score": 0.88
                },
                {
                    "object_id": "obj_2", 
                    "class": "signature",
                    "confidence": 0.87,
                    "bbox": {"x": 300, "y": 300, "width": 150, "height": 50},
                    "extracted_text": "",
                    "quality_score": 0.75
                },
                {
                    "object_id": "obj_3",
                    "class": "amount",
                    "confidence": 0.95,
                    "bbox": {"x": 450, "y": 100, "width": 100, "height": 30},
                    "extracted_text": "$1,250.00",
                    "quality_score": 0.93
                }
            ]
        },
        {
            "image_path": "data/processed/8157196_2.jpg", 
            "detection_id": f"det_{uuid.uuid4()}",
            "model_version": "yolov8n_banking",
            "confidence_threshold": 0.5,
            "processing_time": 1.8,
            "image_size": {"width": 640, "height": 640},
            "detections": [
                {
                    "object_id": "obj_4",
                    "class": "deposit_slip",
                    "confidence": 0.89,
                    "bbox": {"x": 50, "y": 100, "width": 500, "height": 300},
                    "extracted_text": "Deposit Slip - Account: 123456789",
                    "quality_score": 0.81
                },
                {
                    "object_id": "obj_5",
                    "class": "date",
                    "confidence": 0.78,
                    "bbox": {"x": 200, "y": 50, "width": 80, "height": 20},
                    "extracted_text": "2025-09-16",
                    "quality_score": 0.71
                }
            ]
        }
    ]
    
    # 初始化Cosmos DB客户端
    # 注意：这里需要实际的连接字符串
    connection_string = "your_cosmos_db_connection_string"
    cosmos_client = IdempotentCosmosDBClient(
        connection_string=connection_string,
        database_name="banking_documents",
        container_name="processed_documents"
    )
    
    # 初始化处理器
    processor = BankingDocumentProcessor(cosmos_client)
    
    try:
        # 处理检测结果
        report = await processor.process_image_detection_results(detection_results)
        
        print("📊 处理报告:")
        print(f"  处理图片数: {report['processing_summary']['total_images_processed']}")
        print(f"  成功操作数: {report['processing_summary']['successful_operations']}")
        print(f"  失败操作数: {report['processing_summary']['failed_operations']}")
        print(f"  成功率: {report['processing_summary']['success_rate']:.2%}")
        print(f"  执行时间: {report['processing_summary']['execution_time']:.2f}秒")
        
        print(f"\n📄 创建的文档:")
        print(f"  银行文档: {report['operation_details']['documents_created']} 个")
        print(f"  检测对象: {report['operation_details']['objects_created']} 个")
        
        # 如果有失败的操作，尝试重试
        if report['processing_summary']['failed_operations'] > 0:
            print(f"\n🔄 重试失败的操作...")
            retry_report = await processor.retry_failed_operations(report)
            print(f"重试结果: {retry_report}")
        
        # 保存报告
        with open('processing_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ 处理完成！报告已保存到 processing_report.json")
        
    except Exception as e:
        print(f"❌ 处理过程中发生错误: {str(e)}")
        raise

# 配置和运行示例
if __name__ == "__main__":
    print("🚀 开始银行文档批处理示例...")
    asyncio.run(example_banking_document_processing())
