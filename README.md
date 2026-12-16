# 知意模型（Zhiyi Models）

[English](README_EN.md) | **中文**

[知意输入法](https://github.com/dd1000001000/zhiyi_ime)自己训练的模型：按光标前的文字给候选排序、把长拼音组成句子的选词模型，选词时一起打分的词语
n-gram，以及学习模式里翻译候选的离线翻译模型。模型文件在各个 [Release](https://github.com/dd1000001000/zhiyi_models/releases) 里，这里是说明和评测结果。
训练代码和训练、评测数据涉及第三方语料的版权，不公开；[中立选词测试集 v2](benchmarks/neutral-v2)、[v3](benchmarks/neutral-v3)、[v4](benchmarks/neutral-v4)、[v5](benchmarks/neutral-v5) 除外，供别人测试使用。

## 模型一览

| 模型 | 内容 | 知意输入法 | 下载 |
| --- | --- | --- | --- |
| ml-pumpkin-1214 | 多语言选词、整句和续写，16 层宽 384 编码器 + 8 层解码器（4 层自注意力 + 4 层余弦交叉注意力轻量层）、256 词元上文；整句由解码器写并当语言模型重排，新增标点；n-gram 表 200 万行（乘积量化 32 MB）；ONNX 单文件 136 MB，瘦身版 111 MB（预览） | 未接入 | [model-ml-pumpkin-1214](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-pumpkin-1214) |
| ml-flash-1213 | 多语言选词、整句和续写，8 层宽 384 编码器 + 6 层解码器（4 层自注意力 + 2 层轻量交叉注意力）；整句由解码器写并重排，新增标点；n-gram 表 200 万行（32 MB）；ONNX 单文件 116 MB，瘦身版 92 MB（预览） | 未接入 | [model-ml-flash-1213](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-1213) |
| zhen-feather-1212 | 中英文选词、整句和续写一个 ONNX 文件（37.5 MB）：8 层宽 256 编码器、4 层解码器、128 词元上文，n-gram 表 100 万行（乘积量化 16 MB）；新增标点（只重训解码器，选词与 1206 相同） | 1.8.2 起默认模型 | [model-zhen-feather-1212](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-feather-1212) |
| zhen-mini-1212 | 手机用中英文选词、整句和续写，约 12 MB：4 层宽 256 编码器跑两遍、32 词元上文、3.2 万词元、4 位权重，n-gram 表 25 万行（4 MB）；新增标点；ONNX 14.6 MB（瘦身 13.1 MB，解码器 8 位词表版 24.6 MB）（预览） | 未接入 | [model-zhen-mini-1212](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-mini-1212) |
| zhen-feather-preview-1121 | zh-lite-next-preview-1120 加整句：长拼音、注音、粤拼按字组成句子（和 Flash、pumpkin 一样）；词表只留训练数据用到的行，文件更小（预览） | 未接入 | [model-zhen-feather-preview-1121](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-feather-preview-1121) |
| zh-lite-next-preview-1120 | zh-lite-next-preview-1116 的下一版：数据多了很多，续写能出单字（是、我、的），解码器加了记忆表（乘积量化后 16 MB）；续写、补全、中间补全和选词都更好（预览） | 未接入 | [model-zh-lite-next-preview-1120](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-next-preview-1120) |
| zh-lite-next-preview-1116 | zh-lite-next-preview 加中间补全：光标在文字中间时，同时看光标前后的文字，猜中间的词（预览）；文件和原来一样 | 未接入 | [model-zh-lite-next-preview-1116](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-next-preview-1116) |
| zhen-mini-next-preview-1116 | zhen-mini-next-preview 加中间补全（约 10 MB，预览）；文件和原来一样 | 未接入 | [model-zhen-mini-next-preview-1116](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-mini-next-preview-1116) |
| ml-flash-next-preview-1114 | ML-Flash-1103 加六种语言续写（简体、英文、繁体、日、韩、越文：猜下一个词，补全打了一半的词；预览）；8 层，续写解码器 4 层，和选词共用一张词表（ONNX 单文件 94 MB，瘦身版 64 MB） | 1.7.0 起的默认模型（选词和联想） | [model-ml-flash-next-preview-1114](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-next-preview-1114) |
| zh-lite-next-preview | zh-lite-preview 加英文选词，再加简体中文、英文续写（猜下一个词）和中文补全（预览）；选词 8 层、宽 256，续写解码器 4 层 | 未接入 | [model-zh-lite-next-preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-next-preview) |
| zhen-mini-next-preview | zh-lite-next-preview 的缩小版：中英文选词和续写共约 10 MB（3.2 万词元、续写解码器 2 层、4 位权重，ONNX 单文件 12.2 MB 或 safetensors 10.1 MB，预览） | 未接入 | [model-zhen-mini-next-preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-mini-next-preview) |
| zh-lite-preview | 简体、繁体中文选词（预览），8 层、宽 256，紧凑输入格式；大小和计算量约为 Flash 的三分之一 | 未接入（引擎还不支持它的输入格式） | [model-zh-lite-preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-preview) |
| ML-pumpkin-1103 | 多语言选词和组句，12 层，可以缓存上文；没有上文时更准，另附 KV cache 单图和算子融合版 | 未接入 | [model-ml-pumpkin-1103](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-pumpkin-1103) |
| ML-Flash-1103 | 多语言选词和组句，8 层，可以缓存上文；没有上文时更准，另附 KV cache 单图和算子融合版 | 1.6.4–1.6.7 | [model-ml-flash-1103](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-1103) |
| ML-Flash-1031 | 多语言选词和组句，8 层，可以缓存上文 | 未接入 | [model-ml-flash-1031](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-1031) |
| ML-pumpkin-1026 | 多语言选词和组句（简体中文、英文、繁体中文、日文、韩文、越南文），12 层 | 1.6.0–1.6.3 | [model-ml-pumpkin-1026](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-pumpkin-1026) |
| 1.4V2-ML-Preview-1024 | 多语言预览版（ML-pumpkin-1026 的上一版） | 未接入 | [model-ml-preview-1024](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-preview-1024) |
| 1.4V2-Long-L12 | 中英文选词和组句，12 层 | 1.5.12–1.5.18 | [model-zhen-long-l12](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-long-l12) |
| 1.4V2-Long-L18 | 中英文选词和组句，18 层 | 1.5.9–1.5.11 | [model-zhen-long-l18](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-long-l18) |
| ng1017 | 简体中文词语 n-gram | 1.5.10 起 | [ngram-zh-1017](https://github.com/dd1000001000/zhiyi_models/releases/tag/ngram-zh-1017) |
| ngram-ml-1024 | 繁体中文、日文词语 n-gram | 不用 | [ngram-ml-1024](https://github.com/dd1000001000/zhiyi_models/releases/tag/ngram-ml-1024) |
| 离线翻译 V5-Preview | 候选的译文接着上文往下写，9 种语言，带词性头 | 2026-11-15 起（设置里显示为 v5） | [translator-v5-preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v5-preview) |
| 离线翻译 v4-1113-RL | 9 种语言的候选翻译，带词性头 | 2026-11-13 至 11-15 | [translator-v4-1113-rl](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v4-1113-rl) |
| 离线翻译 v4-1026 | 9 种语言的候选翻译，带词性头 | 1.5.17 至 2026-11-13 | [translator-v4-1026](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v4-1026) |
| 离线翻译 v4 | 9 种语言的候选翻译 | 2026-10-24 至 10-26 | [translator-v4](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v4) |
| 离线翻译 v3 | 9 种语言的候选翻译 | 2026-10-24 前 | [translator-v3](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v3) |
| 离线翻译 v2 | 第 2 版，留作参考 | 不再使用 | [translator-v2](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v2) |

- **选词模型**：`*-int8g.zip`、`*-int8.zip` 或 `*-w4.zip` 是 ONNX（`*-slim.zip` 是手机用的更小版本），解压到知意输入法源码的 `models/laya/` 即可使用（[`scripts/fetch_model.py`](https://github.com/dd1000001000/zhiyi_ime/blob/main/scripts/fetch_model.py) 下载默认模型）；
  `*-safetensors.zip` 是不量化的权重，附 README（每种输入序列和前向计算）、测试向量和 candle 参考实现，供其他输入法使用。
- **词语 n-gram**：格式见知意输入法的 [`engine/src/laya/ngram.h`](https://github.com/dd1000001000/zhiyi_ime/blob/main/engine/src/laya/ngram.h)。
- **翻译模型**：`.gguf` 可以直接用 llama.cpp 加载；`*-safetensors.zip` 是 Hugging Face 格式（Qwen3ForCausalLM），模型卡写明了提示词格式。
  知意输入法在设置的“学习”页下载翻译模型（下载地址是 zhiyi_ime 的 [Release translator](https://github.com/dd1000001000/zhiyi_ime/releases/tag/translator)，那里还有 llama.cpp 运行库），不需要手动下载。

## 选词模型与新选词测试集

新做的选词测试集更接近实际打字：文本来自 SkyPile、LCCC 对话、C4 中英文、SODA 对话和 Tatoeba，带光标前的上文，按全拼、简拼、全拼和声母混打、英文只打前几个字母等方式输入，候选是输入法引擎的实际候选。1.5.9–1.5.11 的默认模型知意 1.4V2-Long-L18（[Release model-zhen-long-l18](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-long-l18)，Apache-2.0）是 1.4V2 去掉 4 个滑窗注意力层（22 层 → 18 层），用微调过的 Qwen3.5-9B 老师模型（Apache-2.0）在约 170 万条这样的数据上蒸馏选词：候选放在上文之后，不再带提示词，候选只写一次，所以每页要算的词元少了约四成；组句头沿用 1.4V2 的结构，和编码器一起训练。在输入法引擎里端到端（停顿后），它比 1.4V2 的首选正确率高：中文词和两个词 86.2%（1.4V2 为 84.4%），长句 67.2%（66.2%），英文 90.2%（87.7%），全打声母 77.7%（69.8%），英文只打前几个字母 77.3%（71.4%）；CPU 上一页 14.6 ms，约为 1.4V2 的一半。旧测试集上的长句全拼 61.8%，末字只打声母 30.6%，前面简拼、后面全拼 16.5%，输入法实际候选 77.6%。

图中也列出原始 Laya（Hugging Face 上的 [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya)，基于 mmBERT-base，未经知意微调）作参照：直接用它给候选排序，首选正确率比只按词频还低（中文词和两个词 31.9%，长句 43.6%，英文 68.1%，全打声母 31.7%，英文只打前几个字母 26.3%），CPU 上一页 43.3 ms；知意各版模型的提升来自在输入法实际候选上的微调和蒸馏。

ng1017+1.4V2-Long-L18 在 1.4V2-Long-L18 上加了一个词语 n-gram（三元语言模型）：底座是[幽默输入法](https://github.com/Sraw/youmo-ime)的拼音语言模型（[libime](https://github.com/fcitx/libime) 的模型混入 FineWeb-2 和 Common Crawl 的口语网页），用幽默的工具再混入约 1 亿字的科研文本（[CSL](https://github.com/ydli-ai/CSL) 论文摘要，以及 SkyPile、C4、FineWeb-2 里的科技页面），按相对熵剪枝到二元、三元各 400 万条（79 MB）。选词时每个整句候选加上它给的 ln P（权重在开发集上调），没有上文时也用模型和 n-gram 选词；组句头组出的长句也经过选词头排序（以前组句的第一句直接放在首位）。在输入法引擎里端到端：中文词和两个词 86.2% → 87.6%，长句 67.2% → 74.5%，英文、全打声母和英文只打前几个字母不变；旧测试集的长句全拼 61.8% → 69.0%，末字只打声母 30.6% → 36.6%，前面简拼、后面全拼 16.5% → 21.9%。代价：CPU 上没有上文的页要多算一次模型（中位数约 2 → 11 ms），长句页多一次选词（约 +10 ms），n-gram 文件 79 MB（映射，不读进内存）。

知意 1.4V2-Long-L12（[Release model-zhen-long-l12](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-long-l12)，Apache-2.0，含 safetensors 版）是 1.5.12–1.5.18 的默认模型，1.4V2 只保留 12 层编码器（22 层 → 12 层）的新模型。选词用微调过的 Qwen3.5-9B 老师在约 377 万条数据上蒸馏：1.4V2-Long-L18 的约 170 万条之外，新加约 172 万条 SkyPile、LCCC、C4、SODA 的文本，和约 35 万条 [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)、[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)（ODC-By 1.0）的近年网页，中英文约 3:1。组句头由另一个微调过、按字写出所打汉字的 Qwen3.5-9B 老师蒸馏，用了约 431 万条组句数据，其中 220 万条带老师打分。加上 ng1017 后在输入法引擎里端到端，它和 ng1017+1.4V2-Long-L18 打平：中文词和两个词 87.7%（87.6%），长句 74.9%（74.5%），英文 89.5%（90.2%），全打声母 76.3%（77.7%），英文只打前几个字母 75.7%（77.3%），差别都在抽样误差之内；CPU 上一页 10.4 ms（14.7 ms），快约三成，模型文件 84 MB（96 MB）。1.5.12–1.5.18 输入法带的是 ng1017+1.4V2-Long-L12。

<img src="media/choice2.zh-CN.svg" alt="新选词测试集：(a) 中文词和两个词 (b) 中文长句 (c) 英文单词 (d) 中文全打声母 (e) 英文只打前几个字母 (f) CPU 每页耗时；只按词频、原始 Laya、ng1017+ML-pumpkin-1103、ng1017+ml-flash-next-preview-1114、ng1017+zh-lite-next-preview-1120 与 ng1017+zhen-feather-preview-1121（较早的版本已从图中去掉，成绩见各自的 Release）" width="100%">

多语言预览版 [知意 1.4V2-ML-Preview-1024](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-preview-1024)在 Long-L12 上加了繁体中文、日文、韩文、越南文的选词和繁体、日文的组句；第二版 [知意 ML-pumpkin-1026](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-pumpkin-1026) 补了繁体组句和韩文的数据，是 1.6.0–1.6.3 的默认模型（用它的简体和英文）；8 层的 [知意 ML-Flash-1031](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-1031) 可以缓存上文，每次按键的 CPU 耗时约为 pumpkin 的三分之一（未接入输入法）。1.6.4–1.6.7 输入法的默认模型是 8 层的 [知意 ML-Flash-1103](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-1103)，在 CPU 上缓存上文；1.7.0 起换成在它上面加了续写的 [知意 ml-flash-next-preview-1114](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-next-preview-1114)（选词和组句不变，多了联想）。繁体和日文的词语 n-gram 见 [ngram-ml-1024](https://github.com/dd1000001000/zhiyi_models/releases/tag/ngram-ml-1024)：

<img src="media/ml_pumpkin.zh-CN.svg" alt="知意 ML-Flash-1103 与 ML-pumpkin-1103 各语言的短句（选词）和长句（整句）正确率：简体中文、英文、繁体中文、日文、韩文、越南文" width="100%">


## 续写模型

[知意 zh-lite-next-preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-next-preview) 在 zh-lite-preview 上加了英文候选和一个续写解码器：上屏后猜下一个词（中文模式出简体词，英文模式出英文词），中文还能补全打了前几个字的词。解码器的输出就是模型自己的词元，不靠词表；老师是 Qwen3-1.7B-Base（只用了它给的词）。未接入输入法。

[知意 zhen-mini-next-preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-mini-next-preview) 是它的缩小版，给手机这类空间小的地方用：词表缩到 3.2 万个词元，续写解码器减到 2 层、宽 256，权重 4 位，选词和续写一共约 10 MB。选词和 zh-lite-next-preview 相差在 1 分左右，续写低 1 到 3 分，补全低约 5 分。它的分词器不是 BPE，现在的引擎读不了，所以上面的选词图里没有它（只用模型的成绩见 [comparisons/models](comparisons/models/)）。

[知意 zh-lite-next-preview-1116](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-next-preview-1116) 和 [zhen-mini-next-preview-1116](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zhen-mini-next-preview-1116) 是这两个模型加了**中间补全**的版本，给手机上改字时用：光标在文字中间时，模型同时读光标后面的文字（最多 32 个词元，接在上文后面、用 `<mask>` 隔开），猜中间该填的词，比如“你的作业｜了吗”。训练从原模型接着训两轮，一半数据带光标后的文字；中间补全的标签是 Qwen3-1.7B-Base 只看上文给出的词，再按“词 + 光标后文字”重新打分。图 (d)(e) 是中间补全的成绩；普通续写、补全打了一半的词、选词和中立测试集都和原模型持平。文件、大小和用法都和原来一样，只是权重换了。未接入输入法。

[知意 zh-lite-next-preview-1120](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-zh-lite-next-preview-1120) 是 1116 的下一版，编码器和解码器大小不变，训练数据多了很多（选词 5260 万行，续写 8200 万行），有三处变化。**续写能出单字**：以前只出两字以上的词，现在“是”“我”“的”这类单字也能出（网页文字里约四成的词是单字），调用时可以设最短字数（设成 2 和以前一样只出词）；图 (f) 是含单字的成绩，单字第一个就对 31.4%。**解码器加了记忆表**：把光标前后的几个词元哈希到一张 100 万行的表里，查出来的 4 行作为额外的记忆交给解码器，相当于一个跟着模型一起训练的 n-gram；把表清零各项会掉 2.2 到 4.6 分，训练里见得越多的上下文提升越大。**表用乘积量化存**：每行 16 字节，整张表 16 MB（原来 256 MB），测试集上和原表相差不超过 0.2 分。图 (a)–(f) 里它的续写、补全、中间补全都明显高于 1116，外加的 n-gram 在英文上已不再有用；选词和中立测试集也略有提高。手机用的 4 位瘦身版 59 MB（1116 为 43 MB，多出的是记忆表）。未接入输入法。

[知意 ml-flash-next-preview-1114](https://github.com/dd1000001000/zhiyi_models/releases/tag/model-ml-flash-next-preview-1114) 把续写做到了 ML-Flash-1103 的全部六种语言：简体、英文、繁体中文、日文、韩文、越南文都能猜下一个词，也都能补全打了一半的词（中日文按字，韩、越、英文按词元）。续写解码器读的是选词时本来就要算、会缓存的那段上文，和选词共用一张词表，所以整个模型放在一个 ONNX 文件里（94 MB，瘦身版 64 MB）。新语言的软标签来自 Qwen3-4B-Base，简体和英文沿用 Qwen3-1.7B-Base 的；训练时每一步都混入 Flash 自己的选词和组句数据，选词、组句和中立测试集与 ML-Flash-1103 基本持平。图里只有简体和英文，新语言的成绩见它的发布说明。1.7.0 起是知意输入法的默认模型（瘦身版），选词之外还用来做联想：上屏一个词后在光标处列出接下来可能打的词（简体中文和英文）。

<img src="media/next_word.zh-CN.svg" alt="续写：(a) 中文下一个词 (b) 英文下一个词 (c) 中文补全打了一半的词；(d) 中文中间补全 (e) 英文中间补全 (f) 中文下一个词含单字；只用 n-gram、zhen-mini-next-preview、n-gram+zhen-mini-next-preview、ml-flash-next-preview-1114、n-gram+ml-flash-next-preview-1114、zh-lite-next-preview-1120、n-gram+zh-lite-next-preview-1120、zh-lite-next-preview-1116、zhen-mini-next-preview-1116 与老师 Qwen3-1.7B-Base 的第一个就对和前 5 个里有的比例" width="100%">

## 离线翻译模型

学习模式里语言包查不到的候选由本机的翻译模型翻译，现在用的是知意 V5-Preview（2026-11-15 起，设置里显示为 v5；之前装了旧版本的在设置“学习”页更新）。v3 从 [LMT-60-0.6B](https://huggingface.co/NiuTrans/LMT-60-0.6B) 的 28 层中去掉 8 层，用腾讯 [Hy-MT2-7B](https://huggingface.co/tencent/Hy-MT2-7B) 对约 275 万条输入法候选和句子（中、英、日、韩、法、德、西、俄、越 9 种语言，带光标前的上文）的译文蒸馏而来。v4 在 [Release translator-v4](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v4) 发布，结构和 v3 相同，训练数据增至约 360 万条，新增针对 v3 弱项的约 88 万条（要靠上文选词义的条目由 [Hy-MT2-30B-A3B](https://huggingface.co/tencent/Hy-MT2-30B-A3B) 翻译）和约 1,100 个多义词，并学一个 28 层老师的输出概率。在三个开源测试集上，v4 的 COMET-22 比 v3 高约 2.4–2.5 分（FLORES-200 81.5 → 84.0，WMT24++ 78.1 → 80.5，NTREX-128 79.2 → 81.7），三个都超过 LMT-60 原版（82.2、76.7、81.4）；输出不是目标语言的比例也更低（WMT24++ 0.62% → 0.35%，另外两个都在 0.1% 以下）。两者都是下载约 0.32 GB，显卡上一页约 70 毫秒、CPU 上一页约 0.28 秒，显存和内存都约 1.1 GB。

[知意 v4-1113-RL](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v4-1113-rl) 是 v4-1026 之后的版本，结构、下载大小和速度都和它一样，2026-11-13 至 11-15 输入法使用它（翻译清单第 7 版）。它从 v4-1026 出发，先多学了 320 万条新译文（其中约 100 万条补的是 v4-1026 最弱的方向：日、韩、法、德、西、俄、越语译成英文和中文，以及译成法、德、西、俄语的句子），再和 v4-1026 按 0.7 / 0.3 平均权重，最后做一轮强化学习，奖励只检查能核对的东西（数字和专名有没有保留、是不是目标语言、多义词选没选对），不用任何打分模型。词性头为它重新训练过。

[知意 V5-Preview](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v5-preview) 2026-11-15 起输入法使用它（翻译清单第 8 版，设置里显示为 v5）。结构、大小和速度与 v4-1113-RL 相同，新的地方是候选的译文接着上文往下写：“我今天很”后面的“想你”译成“miss you”，而不是单独一句“I miss you.”；主语、人称、数和时态跟着上文走，不加接在后面时不该有的大写和句号；输入法转错的候选照打出的字翻，不按上文猜成别的意思。它从 v4-1113-RL 强化学习之前的平均模型出发，学了约 20 万个带真实上文的候选（接着上文的译文由 [Qwen3.8-27B](https://huggingface.co/Qwen) 写成）和 16 万条 v4-1113-RL 的数据，再做一轮同样只检查能核对的东西的强化学习。整句翻译和 v4-1113-RL 相当、略低；带上文的候选的对比见它的模型卡。词性头为它重新训练过。

<img src="media/translator.zh-CN.svg" alt="离线翻译模型对比：(a)(b)(c) FLORES-200、WMT24++、NTREX-128 的 COMET-22 (d)(e)(f) 不是目标语言的比例 (g) 显卡耗时 (h) 显存 (i) 下载大小 (j) CPU 耗时 (k) 内存，含知意 V5-Preview" width="100%">

[知意 v4-1026](https://github.com/dd1000001000/zhiyi_models/releases/tag/translator-v4-1026) 另带一个 10 MB 的词性头：读翻译模型自己的隐藏状态，按候选前面的上文判断候选的词性，翻成哪种语言都能用，不需要第二个模型，接法见它的 safetensors 包里的 README。1.5.17 起输入法用它在模型译文前标词性（如 `adv./adj. fast`），由打了补丁的 llama-server 在翻译的同时算出（[scripts/llama_server_pos](https://github.com/dd1000001000/zhiyi_ime/tree/main/scripts/llama_server_pos)）。在要看上文才能定词性的词上：

<img src="media/pos_head.zh-CN.svg" alt="知意 v4-1026、v4-1113-RL 和 V5-Preview 的词性头在兼类词上的词性正确率：UD 2.18 测试集 9 种语言的兼类词和手写的中英文对照，与只按词频、不给上文的词性头和 GLM-5.3 对比" width="100%">

## 中立选词测试集 v5：困难集

5,220 行难题：两个词或 6–20 个字的长片段，一半以上是简拼、混拼或末字只打一部分，每行 7–20 个候选，三分之二的行上文很短或没有；只保留出候选的引擎自己排错了的行（挑题不用任何神经网络模型），候选来源和 v3 相同。说明见 [benchmarks/neutral-v5](benchmarks/neutral-v5)，数据在 [Release neutral-v5](https://github.com/dd1000001000/zhiyi_models/releases/tag/neutral-v5)。

## 中立选词测试集 v4：聊天

25,243 行（17,072 行计分）聊天选词题：文本是公开对话测试集 LCCC-base 的 test 部分，上文是对话里前面几句话；候选来源和 v3 相同。LCCC 的作者声明其数据仅限科研用途，所以 v4 只能用于研究和评测。说明见 [benchmarks/neutral-v4](benchmarks/neutral-v4)，数据在 [Release neutral-v4](https://github.com/dd1000001000/zhiyi_models/releases/tag/neutral-v4)。

## 中立选词测试集 v3

16,656 行简体中文拼音选词题：文本是 2026 年 10 月的中文网页，按词打字；每行的候选来自八个开源输入法引擎（知意、Rime 雾凇拼音、Rime 朙月拼音、幽默、libpinyin、fcitx5 libime、青简、水杉）中随机的一个，取它的前 3–20 个，并注明输入法和版本；附打分脚本，可以按引擎分组看结果。说明、字段和用法见 [benchmarks/neutral-v3](benchmarks/neutral-v3)，数据在 [Release neutral-v3](https://github.com/dd1000001000/zhiyi_models/releases/tag/neutral-v3)。

## 中立选词测试集 v2

7,108 行简体中文拼音选词题：文本是 2026 年的中文网页，按词打字，候选来自知意输入法引擎；附打分脚本，任何能给候选排序的模型或输入法都可以测。说明、字段和用法见 [benchmarks/neutral-v2](benchmarks/neutral-v2)，数据在 [Release neutral-v2](https://github.com/dd1000001000/zhiyi_models/releases/tag/neutral-v2)。

## 许可

知意自己训练的模型（各版选词模型、离线翻译模型 v2、v3、v4、v4-1026、v4-1113-RL、V5-Preview、ngram-ml-1024）的权重按 [Apache-2.0](LICENSE) 发布
（2026-10-20 前为 GPL-3.0-only）；词语 n-gram ng1017 随其底座按 [LGPL-2.1-or-later](LICENSE-LGPL-2.1.txt) 发布；
选词模型 safetensors 压缩包里的 `candle_ref/` 参考代码和知意输入法一样按 GPL-3.0-only 发布。上游部分保持各自的许可，
每个压缩包附带对应的许可证。中立选词测试集 v2–v5 的数据库按 ODC-By 1.0 发布（[v2](benchmarks/neutral-v2/LICENSE-DATA.txt)、[v3](benchmarks/neutral-v3/LICENSE-DATA.txt)、[v4](benchmarks/neutral-v4/LICENSE-DATA.txt)、[v5](benchmarks/neutral-v5/LICENSE-DATA.txt)），网页原文的版权归原作者，v4 的对话文本来自 LCCC（MIT，作者声明仅限科研用途，见 [LICENSE-LCCC.txt](benchmarks/neutral-v4/LICENSE-LCCC.txt)），v3–v5 的候选来自各输入法引擎、引擎和词库保持各自的许可，打分脚本按 Apache-2.0 发布。

## 致谢

- [Laya](https://huggingface.co/convaiinnovations/laya)：选词模型的结构与蒸馏用的老师模型（Apache-2.0）
- [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-small)：选词模型的编码器和分词器 mmBERT-small（MIT）
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)（通义千问）：选词和组句头蒸馏用的老师模型，经 LoRA 微调（Apache-2.0），只用了它们的打分
- [LMT-60](https://huggingface.co/NiuTrans/LMT-60-0.6B)（NiuTrans）：离线翻译模型的底座（Apache-2.0）
- [Hy-MT2](https://huggingface.co/tencent/Hy-MT2-7B)（腾讯混元）：离线翻译蒸馏用的老师模型（7B，v4 起还有 [30B-A3B](https://huggingface.co/tencent/Hy-MT2-30B-A3B)）（Apache-2.0）
- [GlotLID](https://huggingface.co/cis-lmu/glotlid)（Apache-2.0）：离线翻译 v4-1113-RL 和 V5-Preview 强化学习时判断译文的语种
- [Qwen3.8-27B](https://huggingface.co/Qwen)（通义千问，Apache-2.0）：离线翻译 V5-Preview 带上文的译文、转错候选的判断和词性头的部分标注
- [幽默输入法](https://github.com/Sraw/youmo-ime)：ng1017 的底座（它的拼音语言模型）和 n-gram 混合工具（LGPL-2.1-or-later）；其底座来自 [libime](https://github.com/fcitx/libime)（LGPL-2.1-or-later），混入的网页来自 [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)（ODC-By）和 [Common Crawl](https://commoncrawl.org)
- [CSL](https://github.com/ydli-ai/CSL)（中文科学文献数据集，Apache-2.0）：ng1017 混入的科研文本
- [jieba](https://github.com/fxsjy/jieba)（MIT）、[OpenCC](https://github.com/BYVoid/OpenCC)、[SudachiPy](https://github.com/WorksApplications/sudachi.rs)：ngram-ml-1024 的词表
- [SkyPile-150B](https://huggingface.co/datasets/Skywork/SkyPile-150B)（昆仑万维天工 Skywork，Skywork Community License）、[LCCC](https://github.com/thu-coai/CDial-GPT)（MIT）、[C4 与 mC4](https://huggingface.co/datasets/allenai/c4)（ODC-BY）、[SODA](https://huggingface.co/datasets/allenai/soda)（CC BY 4.0）、[Tatoeba](https://tatoeba.org)（CC BY 2.0 FR）：选词、组句和翻译训练数据的文本
- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) 与 [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)（ODC-By 1.0）：近年网页，以及繁体中文、粤语、日文、韩文、越南文的文本
- [粤语维基百科](https://zh-yue.wikipedia.org)（CC BY-SA 4.0）：ML-pumpkin-1026 粤拼组句的部分文本
- librime 与 rime 各方案、fcitx5-table-extra、libchewing、Mozc、pypinyin：多语言模型训练数据的候选和读音（只用来生成训练数据，不在模型文件里）
