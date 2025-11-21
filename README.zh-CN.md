<p align="center"><img src="assets/mojigraft.png" alt="MojiGraft 表情合成引擎：五张贴纸及其各自使用的素材" width="100%"></p>

<p align="center"><a href="README.md">English</a>　·　<b>简体中文</b></p>
<p align="center"><a href="MojiGraft.html"><b>下载工作台</b></a>　 /　 <a href="assets/atlas.png">48 张作品</a>　 /　 <a href="#python">Python</a>　 /　 <a href="#合成原理">合成原理</a></p>

**MojiGraft** 是一个可以分层编辑的表情合成引擎。给小熊换上西瓜皮，戴上墨镜和皇冠。想试试糖果条纹？只换花纹，耳朵的形状、墨镜的位置和头顶的皇冠都留在原处。

每张贴纸都对应一份**配方**。浏览器和 Python 读取同一份 JSON。先在工作台里调好一张，再用几行代码把它做成一整套。

## 每次只改一项

<img src="assets/controls.png" alt="三组对照：给幽灵换材质、给彩虹兔换表情、让六种不同的主体共享草莓图案和笑脸。" width="100%">

横着看每一行。第一行，幽灵咧嘴笑的样子没变，身上换了六种外观。第二行，彩虹兔从微笑到眨眼，最后戴上墨镜。第三行，把同一张笑脸和草莓花纹分别放到苹果、小熊、水母等六个主体上。

## 工作台

打开 [**MojiGraft.html**](MojiGraft.html)，在 GitHub 文件页点击右上角的 **Download raw file**，下载后用浏览器打开。素材和渲染器都在这一个文件里，离线可用，无需安装 Python 或下载模型。

1. 从一个主体开始，或在**图鉴**里挑一张作品，载入它的配方。
2. 选择材质、表情和配饰，拖动滑块调节材质强度、五官大小和高低。
3. 导出 **1024 × 1024 透明 PNG**、**分层 SVG** 或 **JSON 配方**。下次打开工作台，点「导入配方」即可接着改。

素材库包含 **13 个主体、12 种材质、6 种表情和 6 件配饰**。后三层都可单独关闭。离线使用时，给朋友发 JSON 配方即可，复制的本机文件链接只在相同路径下有效。

## Python

在项目根目录运行，需 Python 3.10 或以上版本：

```bash
pip install .
mojigraft --host bear --material melon --face cool --hat crown -o bear.png
mojigraft --list
```

把首图中的西瓜熊做成系列贴纸，只需要改变 `material`：

```python
from dataclasses import replace
from mojigraft import Recipe

bear = Recipe('bear', material='melon', face='cool', hat='crown')
bear.save('bear.json')
for surface in ('melon', 'cosmos', 'candy', 'mint'):
    replace(bear, material=surface).save(f'bear-{surface}.png')
```

也可以直接读取工作台导出的配方，把墨镜换成眨眼，再导出 SVG：

```bash
mojigraft --recipe bear.json --face wink -o wink.svg
```

## 合成原理

<img src="assets/layers.png" alt="从幽灵原图中提取轮廓，保留明暗并铺上星空，再换上眨眼的表情。" width="100%">

轮廓只能告诉我们哪里可以上色。给一只猫铺满星空，胡须可能也被盖掉；直接叠一张笑脸，又容易留下两双眼睛。为此，MojiGraft 为每个主体准备了两个底图版本：保留原来的五官，或清除五官、补全底色。

- **换材质。** 按主体轮廓裁切[程序生成的矢量图案](tools/textile.py)，再把从原图提取的明暗叠回去，保留体积感。
- **换表情。** 用[局部遮罩和锚点](tools/compile.py)分开处理五官和胡须等细节。新表情跟着主体定位，同一张笑脸在兔子和水母身上的位置并不相同。
- **加配饰。** 头饰使用独立锚点。遇到较高的帽子，渲染器会下移主体，给帽顶留出空间。

配方记录每层的选择与参数。SVG 中的花纹可以继续编辑，主体和表情以位图嵌入。当前工作台使用已拆分好部件的素材库，不会自动拆解任意上传图片。

<details><summary><b>研究代码与复现</b></summary>

[配对重建实验](experiments/)探讨的是另一个问题：能否直接从两张输入图预测融合结果？[位置感知 U-Net](experiments/models/unet_positional.py)估计哪个输入更适合作为主体，并为每个样本预测空间变换。[扩散模型配置](experiments/finetuning/)则用于探索从描述生成图像。本页展示的作品都由配方引擎渲染。

- 重建离线工作台：`python build.py`，输出为 `dist/index.html`。
- 查看 [48 份图鉴配方](studio/gallery.txt)或 [Python 渲染器](mojigraft/__init__.py)。
- 仓库已包含编译好的素材。如需重新提取，请安装 Pillow、NumPy、OpenCV，确保命令行可调用 `curl`，依次执行 `python tools/fetch.py` 和 `python tools/compile.py`。

</details>

## 授权与致谢

[MIT](LICENSE) · 图形素材改编自 [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji)，遵循其 [MIT 许可](assets/LICENSE-Fluent.txt)。扩散模型实验基于 [open-genmoji](https://github.com/EvanZhouDev/open-genmoji)。
