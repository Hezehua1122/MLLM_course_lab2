# 本地文献与图像管理助手

用中文检索本地论文和图片，直接打开命中的 PDF 页面或原图。添加论文时可指定主题，已有文献库可先预览分类，再批量归档。

## 快速开始

使用 Python 3.10 或 3.11，在项目根目录运行下列命令。将论文放入 `data/papers/`，将图片放入 `data/images/`。

```bash
python -m pip install -r requirements.txt
python main.py index_papers data/papers
python main.py index_images data/images
python main.py search_paper "Transformer 的核心架构是什么？" -k 3 --html temp/papers.html
python main.py search_image "在球场打棒球的人" -k 6 --html temp/images.html
```

首次使用时自动下载模型。索引保存在 `temp/library.sqlite`，再次导入只处理新增或修改的文件。已有本地权重时，可将环境变量 `PAPER_MODEL` 和 `IMAGE_MODEL` 分别设为对应的模型目录。

## 运行结果

测试集包含 [50 篇论文](docs/papers.csv)，共 1,672 页，以及 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 的全部 128 张图片。论文按页切分为 6,312 个片段，图片取自 `coco128/images/train2017/`。

### 论文检索

每篇论文保留相关度最高的片段，结果包含文件路径、页码和原文。使用 `-k` 设置返回数量，添加 `--files-only` 可只输出路径。

```bash
python main.py search_paper "残差连接如何帮助训练深层神经网络？" -k 3 --files-only
```

| 检索问题 | 首条结果 | 所在页 |
| --- | --- | ---: |
| Transformer 的核心架构是什么？ | Transformer.pdf | 3 |
| 残差连接如何帮助训练深层神经网络？ | ResNet.pdf | 2 |
| 如何根据句子语义计算相似度？ | Sentence-BERT.pdf | 7 |
| 视觉语言动作模型如何控制机器人？ | OpenVLA.pdf | 3 |

![论文检索结果，首条为 Transformer 原文第 3 页](docs/papers.png)

### 以文搜图

输入自然语言描述后，系统按图文相似度返回图片。打开 `temp/images.html` 可查看缩略图和原图。

![以文搜图结果，前三张分别展示棒球场、击球手和比赛现场](docs/images.png)

### 单篇分类与批量归档

单篇分类会将 PDF 移动到对应主题目录。下面的命令将 `ResNet.pdf` 归入 `data/papers/CV/`。

```bash
python main.py add_paper data/inbox/ResNet.pdf --topics "CV,NLP,RL" --output data/papers
```

批量整理会递归扫描目录。第一条命令预览去向，第二条执行移动并导出归档清单。

```bash
python main.py organize_papers data/papers --topics "计算机视觉,自然语言处理,多模态学习,生成模型,强化学习,具身智能" --dry-run
python main.py organize_papers data/papers --topics "计算机视觉,自然语言处理,多模态学习,生成模型,强化学习,具身智能" --html temp/archive.html
```

50 篇论文全部归档，实际路径与预览逐项一致。重名文件自动追加序号，移动后同步更新索引。

![六个主题文件夹及各自的论文清单](docs/archive.png)

## 技术实现

| 模块 | 方法 |
| --- | --- |
| 论文索引 | 使用 PDFium 提取原文和页码，按 320 个词元切分，相邻片段重叠 48 个词元。用 `intfloat/multilingual-e5-small` 编码为 384 维向量。 |
| 论文检索 | 扩展中英文术语，结合论文开篇和具体片段的相关度排序，降低密集引文的权重。 |
| 主题分类 | 用论文前三个片段表示研究主题，结合主题向量与术语出现次数打分。支持自定义主题。 |
| 图文检索 | 使用 `google/siglip2-base-patch16-224` 将文字和图片映射到同一 768 维空间，计算余弦相似度。 |
| 本地存储 | 使用 SQLite 保存路径、文件状态、片段及向量，使用 NumPy 完成检索排序。 |
