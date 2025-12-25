<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/identity/wordmark-dark.svg"><img width="410" src="assets/identity/wordmark.svg" alt="MojiGraft"></picture></p>
<h1 align="center">从视觉参考中学习可控的概念合成</h1>
<p align="center"><a href="README.md">English</a> · <b>简体中文</b>　 /　 <a href="#architecture">总体架构</a> · <a href="#learning">视觉学习</a> · <a href="#recipe">Graft Recipe</a> · <a href="#code">研究代码</a> · <a href="#studio">工作台</a></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/principle-dark.png"><img width="100%" src="assets/research/principle.png" alt="概念示意：保留 A 的环形结构，在局部引入 B 的表面起伏。"></picture></p>

**如何把两个视觉概念合成一幅连贯的新图像，同时保留二者最有辨识度的特征？**

MojiGraft 是一个研究**多参考图像条件下可控视觉合成**的开源计算机视觉项目。我们从 **104,687 组配对合成样本**出发，选择 Emoji 作为研究对象。在这样紧凑的画面里，一段轮廓、几笔表情或一种重复纹理，就足以决定人们认出了什么。我们的核心假设是：**两张参考图之间的组合关系，本身就是值得学习的视觉表示。**

看上面的示意图。蓝色圆环中央的空洞和外轮廓一样重要；红色物体最鲜明的特征却是表面的棱脊，而非球形。要把二者结合起来，模型既要知道哪里应当留空，又要知道哪种起伏值得迁移。为两张图各分配一个全局权重，无法表达这两个选择。

<a id="architecture"></a>

## 总体架构 · 将组合决策与图像绘制分开

我们把这种关系称为**视觉嫁接（Visual Graft）**。主体提供构图的坐标系，供体提供有辨识度的属性，操作决定这一属性如何改变主体。**Graft Recipe** 将这些决策显式地表示出来。这样，即使两张参考图保持不变，也可以改变对它们的组合方式。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/architecture-dark.png"><img width="100%" src="assets/research/architecture.png" alt="双参考图编码、跨图推理、组合规划与配方表示，以及重建、生成式编辑和显式合成三条路径。"></picture></p>

*图 1｜方法设计。三条合成路径分别对应不同的渲染选择。渲染器仍能访问原始参考图及其特征，配方负责指定如何使用这些视觉信息。*

研究从一个更直接的问题开始：给定两张输入图，能否直接预测目标图？沿着这条路线，每一步都把原本藏在端到端映射中的一个决策单独提取出来。

| 研究问题 | 技术路线 | 显式建模的对象 |
| :--- | :--- | :--- |
| 两张图能否预测第三张图？ | U-Net 与 SE-UNet | 多尺度重建与通道选择 |
| 哪张图决定整体构图？ | Positional U-Net | 主次关系、尺度与位移 |
| 哪些视觉特征应该迁移到哪里？ | 跨参考图推理 | 供体区域与局部空间对应 |
| 同一对输入为何只能有一个答案？ | 多参考条件生成 | 可供选择的结构与局部外观 |
| 如何只改变其中一个决定？ | Graft Recipe 与区域绑定 | 操作类型、影响范围与保护对象 |

<a id="learning"></a>

## 1 · 从配对图像学习合成

### 从可见的结果，学习不可见的决策

每组数据由两张 RGB 参考图 **A**、**B** 和一张设计好的合成图 **Y** 组成。目标图记录了设计者对这组输入的一种解读，却没有标明谁是主体、迁移了什么，或者还有哪些解读同样成立。

重建数据划分包含 83,749 组训练样本、10,469 组验证样本和 10,469 组测试样本。数据管线先解析多码点 Emoji，再匹配参考图和目标图。裁剪和翻转对三张图同步执行：如果只翻转其中一张，原本正确的部件对应就会变成互相矛盾的监督信号。

$$
\hat Y = G_\theta([A;B]), \qquad \mathcal L_{rec}=(1-\alpha)\|\hat Y-Y\|_1+\alpha(1-\mathrm{SSIM})+\lambda\,\mathrm{LPIPS}.
$$

两张输入沿通道维拼成六通道张量。**U-Net** 通过跳跃连接向解码端传回精细轮廓，**SE-UNet** 根据池化后的上下文重新分配通道权重。重建目标结合像素误差与局部结构相似性，也可以加入感知距离。这些损失能衡量预测图和目标图的差异，却不会直接告诉解码器某一段轮廓该继承自谁。

### 空间感知融合：谁决定构图？

**Positional U-Net** 在融合之前保留两路独立特征。两个卷积分支分别处理各自的 RGB 输入，共享评分头估计每个来源作为构图中心的适合程度。训练时，将两路分数归一化，对“A 居中、B 在外围”和“B 居中、A 在外围”两种布局进行加权；推理时选择分数更高的布局。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/positional-dark.png"><img width="100%" src="assets/research/positional.png" alt="两路卷积特征进入中心评分和逐样本仿射采样模块，随后通过四级 U-Net 和两个空间门控恢复图像。"></picture></p>

*图 2｜Positional U-Net。C 表示基础通道数。虚线传递源特征或编码器跳跃特征，最后两级解码器引入空间门控。*

每个分支都为**每个样本**预测两个方向的缩放与位移。中心分支限制平移，外围分支允许偏移。两路特征经过逆仿射网格采样，再拼接到共同的构图空间。解码时，归一化坐标与径向中心先验共同调制重建特征，空间门控决定各位置应当使用多少解码特征、保留多少跳跃特征。最后一级跳跃连接还接收来自浅层的位置引导。

中心评分回答了“谁占据画面中心”，却无法代替属性选择。一枚很小的纹样可能只占几个像素，却是供体最容易被认出的部分。**构图中的主次与语义上的贡献，是两个不同的变量。**

## 2 · 从角色判断到局部对应

组合规划需要两种尺度的证据。全局描述用于判断谁提供主体结构，稠密特征则保留迁移属性所需的局部细节。角色随具体操作而定，不应由输入顺序或物体类别永久指定。

**如何从三元组学习组合关系？** 在训练中，可以将目标轮廓分别与对齐后的两个来源比较，为主体判断提供弱监督。对于目标偏离主体的区域，再寻找能被另一张图解释的特征。同一来源反复出现在不同组合中，有助于分辨哪些线索稳定地代表身份，哪些属性会随搭配对象而变化。当两种解释的轮廓相似度接近时，应保留两种候选关系。仅凭轮廓重合度，很难判断结构混合中的贡献归属。

**如何把属性绑定到位置？** 设 *i* 为主体位置，*j* 为供体位置，*S* 为供体候选区域。局部对应可表示为：

$$
P_{ij}=\mathrm{softmax}_{j\in S}\left(q_i^\top k_j/\sqrt d+b_{ij}\right),\qquad T_i=\sum_{j\in S}P_{ij}v_j.
$$

主体位置的查询向量在 *d* 维共享特征空间中匹配供体的键向量，偏置项 *b* 表达几何兼容性。供体的值向量按对应权重聚合，得到主体坐标系下的迁移特征。纹理可以让多个位置重复引用同一块图案，部件替换则要求接缝在空间上连续。两者需要不同的对应约束。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/binding-dark.png"><img width="100%" src="assets/research/binding.png" alt="供体局部区域映射到弯曲的主体网格，内部关键细节和外部区域受到保护。"></picture></p>

*图 3｜区域绑定原理示意。空间对应决定从哪里读取视觉信息，编辑掩码决定这些信息可以改动哪些像素。*

## 3 · 从图像重建走向条件生成

回到开头的圆环。红色棱脊可以只改变环面上的明暗，也可以使外轮廓随之起伏。将两种设计取平均，边缘容易变得含混。换一个随机种子可以改变细节，却很难准确表达“这一次只改变表面”。

因此，我们将**选择哪种编辑**与**如何画出这一编辑**分开建模：

$$
R\sim p_\phi(R\mid A,B),\qquad Y\sim p_\theta(Y\mid A,B,R).
$$

前一个分布描述合理的候选配方。用户可以指定主体，将其他决定留给规划器。后一个分布描述给定配方后仍然成立的图像。固定配方，可以探索同一意图的不同画法；更换操作，则是在改写组合意图本身。

**扩散模型与 LoRA。** FLUX.1 与 LoRA 路线研究如何让生成先验适应 Emoji 的视觉风格。低秩更新改变模型对一类图像的表达倾向，具体参考图的轮廓和纹理则应由图像条件提供。在多参考生成架构中，主体图约束整体布局，供体的视觉词元提供局部外观，操作描述规定变化方式，空间条件限制供体信息在去噪过程中影响哪些位置。

当编辑产生原图中找不到对应关系的新像素时，这种分工尤其重要。新露出的边缘、遮挡关系和接触阴影需要生成先验来补全；需要保护的眼部轮廓已有精确来源，无需再让模型猜一次。

<a id="recipe"></a>

## 4 · Graft Recipe：可编辑的视觉组合关系

配方描述**谁提供什么、放在哪里、哪些特征必须保留**。它由一次角色分配与一组有序操作组成。每次操作将供体属性绑定到主体区域，并规定身份保护条件。顺序也有语义：先绘制表面、再添加附件，附件就不会被后续的表面图案覆盖。

| 操作 | 从供体读取的证据 | 空间绑定与保护规则 |
| :--- | :--- | :--- |
| **Pattern · 纹理迁移** | 重复单元、方向、局部对比度 | 将纹样投射到表面，保留主体轮廓和明暗 |
| **Recolor · 颜色迁移** | 调色板与相对色彩分布 | 调整色度，保留亮度结构 |
| **Attach · 附件添加** | 可分离的独立物体 | 估计接触点、尺度和遮挡顺序，允许扩展画布 |
| **Replace · 部件替换** | 局部结构及边界 | 匹配连接位置，重建接缝附近的过渡 |
| **Expression · 表情迁移** | 五官之间的相对布局 | 在主体面部坐标系中迁移相对位移 |
| **Hybrid · 结构混合** | 两个来源的结构线索 | 放宽轮廓约束，分别指定身份锚点 |

### 将身份保持写成空间约束

设 **H** 为输出坐标系中的主体图，**G** 为候选渲染图，**E** 为允许编辑的区域，**K** 为需要保护的区域。对使用二值保护掩码的局部编辑，有：

$$
M=E\odot(1-K),\qquad Y=(1-M)\odot H+M\odot G.
$$

即使保护区域位于可编辑表面内部，也优先执行保护。边界羽化只向可编辑的一侧延伸。当 *K* 等于一时，对应像素直接取自主体。对于结构混合，强行保留整条原始轮廓反而会阻止编辑，此时应通过关键点、部件比例或局部辨识特征来定义身份。

### 从 Emoji 走向通用视觉参考

未见组合考察熟悉的概念能否重新搭配。未见供体考察能否在没有类别先验的情况下找到可迁移属性。未见主体考察同一关系能否适应陌生几何结构。外部插画还引入了画风变化和更难分离的前景。这些问题分别对应不同层次的泛化能力。

在系列角色设计中，可以固定操作和供体特征，针对每个姿态重新计算绑定关系，并保护各自的身份标记。跨图像复用的单位是一条设计规则，而非一组固定的像素坐标。

<a id="code"></a>

## 研究代码

| 方向 | 入口 |
| :--- | :--- |
| 三元组构建 | [配对匹配](experiments/prepare_dataset.py) · [数据集与同步变换](experiments/emoji_dataset.py) |
| 图像重建 | [U-Net](experiments/models/unet.py) · [SE-UNet](experiments/models/unet_se.py) · [Positional U-Net](experiments/models/unet_positional.py) |
| 训练监督 | [损失函数](experiments/losses.py) · [训练入口](experiments/train_unet.py) · [评价指标](experiments/metrics.py) |
| 生成建模 | [图像生成](experiments/generateImage.py) · [LoRA 索引](experiments/lora/info.json) · [微调指南](experiments/finetuning/README.md) |
| 显式渲染 | [图层编译](tools/compile.py) · [Python 渲染器](mojigraft/__init__.py) · [浏览器渲染器](studio/app.js) |

<a id="studio"></a>

## Studio · 编辑与复用组合设计

按下方说明安装依赖后，在仓库根目录运行 `python build.py`，然后用浏览器打开 `dist/index.html`。Studio 离线运行**显式渲染分支**。从内置素材中选定主体，调整表面或表情，然后导出透明 PNG、分层 SVG 或 JSON 配方。SVG 同时保留嵌入式位图、矢量路径与掩码。

Python 包提供同一渲染器的配方接口。在仓库根目录使用 Python 3.10 或更高版本执行：

```bash
python -m pip install -e .
python -m mojigraft --list
```

```python
from mojigraft import Recipe

edit = Recipe(host="cat", material="cosmos", face="wink", strength=80)
edit.save("edit.json")
edit.save("composition.svg")
```

```bash
python -m mojigraft --recipe edit.json -o composition.png
```

## 资源与致谢

[品牌资产](assets/identity/) · [可编辑科研插图](assets/research/) · [MIT 许可证](LICENSE)

显式渲染分支采用 [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji)，遵循其 [MIT 许可证](assets/LICENSE-Fluent.txt)。生成研究部分参考 [Open Genmoji](https://github.com/EvanZhouDev/open-genmoji)。第三方模型与数据集遵循各自的使用条款。文中样本数量对应研究数据划分，源代码包不含训练图像及模型权重。
