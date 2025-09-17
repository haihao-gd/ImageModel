import os
import glob

print("🔍 项目状态检查")
print("=" * 40)

# 检查处理的图片
processed_count = len(glob.glob("data/processed/*.jpg"))
print(f"📷 处理后的图片: {processed_count} 个")

# 检查标注文件
annotation_count = len(glob.glob("data/annotations/*.txt"))
print(f"🏷️  标注文件: {annotation_count} 个")

# 检查数据集分割
train_dir = "data/dataset_split/train/images"
val_dir = "data/dataset_split/val/images"
test_dir = "data/dataset_split/test/images"

if os.path.exists(train_dir):
    train_count = len(os.listdir(train_dir))
    val_count = len(os.listdir(val_dir))
    test_count = len(os.listdir(test_dir))
    print(f"📚 训练集: {train_count} 个")
    print(f"🔍 验证集: {val_count} 个") 
    print(f"🧪 测试集: {test_count} 个")
else:
    print("❌ 数据集分割不存在")

# 检查训练结果
train_runs = glob.glob("runs/train/document_detection_*")
print(f"🚀 训练运行次数: {len(train_runs)}")

if train_runs:
    latest_run = max(train_runs)
    print(f"📁 最新训练: {latest_run}")
    
    # 检查权重文件
    weights_dir = os.path.join(latest_run, "weights")
    if os.path.exists(weights_dir):
        weights = os.listdir(weights_dir)
        print(f"⚖️  权重文件: {len(weights)} 个 - {weights}")

print("\n✅ 项目状态检查完成!")
