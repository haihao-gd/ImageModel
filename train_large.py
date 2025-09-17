import sys
sys.path.append('.')
from src.models.yolo_model import DocumentYOLOModel

print("🚀 开始大规模YOLO模型训练...")
print("=" * 50)

# 初始化模型
model = DocumentYOLOModel()

print('📊 训练配置:')
print('  - 数据集: 364个图片 (~254训练 + ~72验证 + ~38测试)')
print('  - 训练轮次: 50 epochs (提升到50轮)')
print('  - 图片尺寸: 640x640')
print('  - 批次大小: 4 (增加批次大小)')
print('  - 设备: CPU')
print('  - 模型: YOLOv8n (nano)')
print()

# 开始大规模训练
result = model.train(
    data_config='config/dataset.yaml',
    epochs=10,
    img_size=640,
    batch_size=4,
    device='cpu',
    workers=2
)

print()
print("🎉 大规模训练完成!")
print(f"📁 模型保存位置: {result}")
print("🔍 可以在 runs/train/ 目录查看训练结果和可视化图表")
