import os
import requests
import json
from tqdm import tqdm
from urllib.parse import urlparse, unquote
from concurrent.futures import ThreadPoolExecutor

# 配置
METADATA_URL = "https://raw.githubusercontent.com/xsalazar/emoji-kitchen-backend/main/app/metadata.json"
OUTPUT_DIR = "dataset/fusion_images"
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.json")

MAX_THREADS = 16

def download_file(url, path):
    if os.path.exists(path):
        return True
    
    try:
        response = requests.get(url, stream=True, timeout=10)
        response.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except requests.exceptions.RequestException as e:
        print(f"下载失败: {e} - {url}")
        return False

def download_image_task(url, path, filename):
    if os.path.exists(path):
        return f"文件已存在，跳过: {filename}"
    try:
        img_response = requests.get(url, timeout=10)
        img_response.raise_for_status()
        with open(path, 'wb') as img_file:
            img_file.write(img_response.content)
        return f"成功下载: {filename}"
    except requests.exceptions.RequestException as e:
        return f"下载失败: {filename} - {e}"

def download_emoji_kitchen_images():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    if not download_file(METADATA_URL, METADATA_PATH):
        print("无法下载元数据文件，脚本退出。")
        return

    print("正在解析元数据并准备下载任务...")
    with open(METADATA_PATH, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    tasks = []
    for emoji_codepoint, emoji_data in metadata['data'].items():
        combinations = emoji_data.get('combinations', {})
        for combo_codepoint, combo_list in combinations.items():
            for combo_data in combo_list:
                gstatic_url = combo_data.get('gStaticUrl')
                if gstatic_url:
                    path_parts = unquote(urlparse(gstatic_url).path).split('/')
                    filename = path_parts[-1]
                    file_path = os.path.join(OUTPUT_DIR, filename)
                    tasks.append((gstatic_url, file_path, filename))
                else:
                    print(f"警告: 组合 {combo_codepoint} 没有 gStaticUrl")

    print(f"总计找到 {len(tasks)} 个图片。")

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        results = list(tqdm(executor.map(lambda p: download_image_task(*p), tasks), total=len(tasks), desc="下载融合图片"))
    
    print("\n所有融合图片下载完成。")

if __name__ == "__main__":
    download_emoji_kitchen_images()