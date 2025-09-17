import sys
sys.path.append('.')
from src.utils.data_utils import split_dataset
import shutil
import os

print("开始重新分割大规模数据集...")

# 删除旧的分割
if os.path.exists('data/dataset_split'):
    shutil.rmtree('data/dataset_split')
    print("已清理旧数据集分割")

# 重新分割更大的数据集
result = split_dataset(
    image_dir='data/processed',
    annotation_dir='data/annotations',
    output_dir='data/dataset_split',
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1
)

print('🎉 大规模数据集分割完成!')
print(f'  📚 训练集: {len(result["train"])} 个文件')
print(f'  🔍 验证集: {len(result["val"])} 个文件')
print(f'  🧪 测试集: {len(result["test"])} 个文件')
total = len(result['train']) + len(result['val']) + len(result['test'])
print(f'  📊 总计: {total} 个文件')
