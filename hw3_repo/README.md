# 作业三 - NLP 自然语言处理

## 任务五：Seq2Seq 德语到英语翻译

**文件：** `任务五_Seq2seq_德语翻译.ipynb`

**内容：** 基于双层 LSTM 的 Seq2Seq 模型，将德语文本翻译为英语。

**说明：**
- 数据集：从 `bentrevett/multi30k` 下载的德英双语翻译数据集
- 由于网络原因，数据集已下载至本地 `multi30k/` 目录（JSONL 格式）
- Notebook 中已补充所有缺失的 Markdown 说明单元格（共 11 处）
- 模型参数：13,898,501 个可训练参数
- 训练 1 轮后，验证集 Loss: 4.985，PPL: 146.189
- 翻译测试（测试集第0条）："Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt." → "<sos> a man in a a a . <eos>"（1轮训练效果有限）
- 预训练模型权重：`tut1-model.pt`

**依赖包：**
```
torch, torchtext, datasets, spacy, en_core_web_sm, de_core_news_sm
```

---

## 任务六：基于 GPT 的中文文本续写

**文件：** `任务六_GPT中文续写.py`

**模型：** `uer/gpt2-chinese-cluecorpussmall`（Hugging Face）

**学号最后一位：1**

**续写句子开头：** "当人类第一次踏上火星"

**续写结果示例：**
> 当人类第一次踏上火星。这本书不错内容很细致全面很贴近实际生活但是我发现我看得太少了觉得它只适合想象的东西而已。感觉没有在地球上的那么多书都好。但是我喜欢他写...

**依赖包：**
```
torch, transformers>=4.30,<5.0
```

**模型文件：** `model_files/` 目录（含 config.json, pytorch_model.bin, vocab.txt 等）

---

## 目录结构

```
hw3_repo/
├── 任务五_Seq2seq_德语翻译.ipynb   # 任务五 Notebook
├── 任务六_GPT中文续写.py            # 任务六 Python 脚本
├── multi30k/                       # 德英翻译数据集（本地）
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── model_files/                    # GPT 中文模型文件（本地）
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── vocab.txt
│   ├── tokenizer_config.json
│   └── special_tokens_map.json
├── tut1-model.pt                   # 训练好的 Seq2Seq 模型权重
└── README.md                       # 本文件
```
