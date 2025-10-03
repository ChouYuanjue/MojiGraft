import os
import json
import shutil
from sklearn.model_selection import train_test_split

# 配置
FUSION_IMAGES_DIR = "dataset/fusion_images"
EMOJI_IMAGES_DIR = "dataset/emoji_images"
OUTPUT_DIR = "dataset/processed"
TRAIN_RATIO = 0.8
TEST_RATIO = 0.1
VAL_RATIO = 0.1

def ensure_directory(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def parse_filename(filename):
    base_name = os.path.splitext(filename)[0]
    emoji_parts = base_name.split('_')

    if len(emoji_parts) < 2 or not all(part.startswith('u') for part in emoji_parts):
        return None
    
    # 这里我们简单地按第一个emoji和第二个emoji来分割，没有考虑一个emoji由多个代码点组成的情况
    for i, part in enumerate(emoji_parts):
        if i > 0 and part.startswith('u'):
            emoji1 = '_'.join(emoji_parts[:i])
            emoji2 = '_'.join(emoji_parts[i:])
            return emoji1, emoji2

    return None

def create_dataset():    
    ensure_directory(OUTPUT_DIR)
    ensure_directory(os.path.join(OUTPUT_DIR, "train"))
    ensure_directory(os.path.join(OUTPUT_DIR, "val"))
    ensure_directory(os.path.join(OUTPUT_DIR, "test"))
    
    data_mapping = []
 
    fusion_files = [f for f in os.listdir(FUSION_IMAGES_DIR) if f.endswith('.png')]
    
    print(f"找到 {len(fusion_files)} 个融合图像")
    
    for i, fusion_file in enumerate(fusion_files):
        result = parse_filename(fusion_file)
        if result is None:
            continue
            
        emoji1, emoji2 = result

        emoji1_path = os.path.join(EMOJI_IMAGES_DIR, emoji1 + '.png')
        emoji2_path = os.path.join(EMOJI_IMAGES_DIR, emoji2 + '.png')
        fusion_path = os.path.join(FUSION_IMAGES_DIR, fusion_file)
        
        if not (os.path.exists(emoji1_path) and os.path.exists(emoji2_path)):
            continue

        data_mapping.append({
            'emoji1': emoji1,
            'emoji2': emoji2,
            'fusion': fusion_file
        })
        
        if (i + 1) % 1000 == 0:
            print(f"已处理 {i + 1}/{len(fusion_files)} 个融合图像")
    
    print(f"成功处理 {len(data_mapping)} 个有效数据样本")

    train_data, temp_data = train_test_split(data_mapping, test_size=TEST_RATIO + VAL_RATIO, random_state=42)
    val_data, test_data = train_test_split(temp_data, test_size=TEST_RATIO / (TEST_RATIO + VAL_RATIO), random_state=42)

    with open(os.path.join(OUTPUT_DIR, "train_data.json"), 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(os.path.join(OUTPUT_DIR, "val_data.json"), 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    
    with open(os.path.join(OUTPUT_DIR, "test_data.json"), 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print(f"数据集划分完成：")
    print(f"- 训练集: {len(train_data)} 个样本")
    print(f"- 验证集: {len(val_data)} 个样本")
    print(f"- 测试集: {len(test_data)} 个样本")
    
if __name__ == "__main__":
    create_dataset()