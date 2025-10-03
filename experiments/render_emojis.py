import os
import sys
from PIL import Image, ImageFont
from pilmoji import Pilmoji
import concurrent.futures
import multiprocessing

try:
    from emoji import EMOJI_DATA
    ALL_EMOJIS = list(EMOJI_DATA.keys())
except Exception:
    try:
        from emoji import UNICODE_EMOJI
        ALL_EMOJIS = list(UNICODE_EMOJI.keys())
    except Exception:
        raise

FONT_PATH = os.path.join("resources", "NotoColorEmoji-Regular.ttf")
OUT_DIR = os.path.join("dataset", "emoji_images")
TARGET_SIZE = 534
FILL_RATIO = 0.94
TEMP_CANVAS = 2048  
SKIP_EXISTING = True
DPI = 300  # 高DPI保存

os.makedirs(OUT_DIR, exist_ok=True)

def emoji_to_filename(e: str) -> str:
    codes = ["u{:x}".format(ord(ch)) for ch in e]
    return "_".join(codes) + ".png"

def render_single_emoji(e: str, out_file: str):
    try:
        img = Image.new("RGBA", (TEMP_CANVAS, TEMP_CANVAS), (0, 0, 0, 0))
        base_font_size = int(TEMP_CANVAS * 0.9)
        font = ImageFont.truetype(FONT_PATH, base_font_size)
        with Pilmoji(img) as pilmoji:
            pilmoji.text((0, 0), e, font=font)

        bbox = img.getbbox()
        if not bbox:
            return False
        cropped = img.crop(bbox)

        w, h = cropped.size
        scale = min((TARGET_SIZE * FILL_RATIO) / w, (TARGET_SIZE * FILL_RATIO) / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cropped.resize((new_w, new_h), resample=Image.LANCZOS)

        out_img = Image.new("RGBA", (TARGET_SIZE, TARGET_SIZE), (0, 0, 0, 0))
        offset_x = (TARGET_SIZE - new_w) // 2
        offset_y = (TARGET_SIZE - new_h) // 2
        out_img.paste(resized, (offset_x, offset_y), resized)

        # 关键：保存前统一转 RGBA
        out_img = out_img.convert("RGBA")
        out_img.save(out_file, dpi=(DPI, DPI))

        return True
    except Exception as exc:
        sys.stderr.write(f"渲染失败 {out_file}: {exc}\n")
        return False

def process_emoji(e):
    fname = emoji_to_filename(e)
    out_file = os.path.join(OUT_DIR, fname)
    if SKIP_EXISTING and os.path.exists(out_file):
        return True
    return render_single_emoji(e, out_file)

def main():
    if not os.path.isfile(FONT_PATH):
        print(f"字体文件不存在: {FONT_PATH}", file=sys.stderr)
        return
    total = len(ALL_EMOJIS)
    print(f"开始渲染 {total} 个 emoji...")
    workers = min(32, multiprocessing.cpu_count())
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_emoji, e): e for e in ALL_EMOJIS}
        for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
            ok = f.result()
            done += 1
            if done % 50 == 0 or not ok:
                print(f"[{done}/{total}] 完成 {futures[f]!r}")
    print(f"完成，总共生成 {done} 张图片，保存在 {OUT_DIR}")

if __name__ == "__main__":
    main()
