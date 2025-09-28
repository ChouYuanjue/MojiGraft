import json
import os
import emoji

def get_combined_description(emoji_string: str, emoji_data: dict) -> str:
    descriptions = []
    for emoji_char in emoji_string:
        if emoji_char in emoji_data:
            descriptions.append(emoji_data[emoji_char])
    return " ".join(descriptions)

# 直接运行此文件时生成映射文件
if __name__ == "__main__":
    dataset_dir = 'dataset'
    os.makedirs(dataset_dir, exist_ok=True)

    emoji_to_description = {}

    for emj in emoji.EMOJI_DATA:
        desc = emoji.EMOJI_DATA[emj]['en']
        if ':' in desc:
            desc = desc.split(':')[1].replace('_', ' ').strip()
        emoji_to_description[emj] = desc

    output_file = os.path.join(dataset_dir, 'emoji_description_mapping.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(emoji_to_description, f, ensure_ascii=False, indent=2)

    print(f"成功生成emoji描述映射文件，共包含 {len(emoji_to_description)} 个emoji")
    print(f"文件保存位置: {output_file}")