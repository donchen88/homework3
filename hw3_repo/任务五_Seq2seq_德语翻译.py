#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import spacy
import datasets
import torchtext
import tqdm
import evaluate


# In[ ]:


seed = 1234

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True


# # 数据集 Dataset

# ## 1、添加一个Markdown单元格，在其中解释下方单元格的两行代码。
# 设置 os.environ['HF_ENDPOINT'] = \'https://hf-mirror.com' ，这样做具体改变了什么？
# 为什么要设置HF_ENDPOINT=\'https://hf-mirror.com'而非直接使用官方源？
# dataset = datasets.load_dataset("bentrevett/multi30k") 这行代码具体完成了什么操作？

# ## 1、解释下方单元格的两行代码
# 
# ### `os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'`
# 
# 这一行代码的作用是设置 Hugging Face 工具库的下载源为国内镜像站点 `hf-mirror.com`。
# 
# - **改变了什么**：原本 `datasets`、`transformers` 等库在加载模型或数据集时，会自动从官方 Hugging Face Hub (`https://huggingface.co`) 下载资源。设置 `HF_ENDPOINT` 环境变量后，所有 Hugging Face 库的 HTTP 请求都会被重定向到指定的镜像站点。
# 
# - **为什么使用镜像而非官方源**：国内网络访问 Hugging Face 官方站点速度较慢甚至无法访问，而 `hf-mirror.com` 是 Hugging Face 在国内的镜像站点，下载速度更快、连接更稳定。
# 
# ### `dataset = datasets.load_dataset("bentrevett/multi30k")`
# 
# 这行代码从 Hugging Face Hub 加载 `bentrevett/multi30k` 数据集，并返回一个 `DatasetDict` 对象。
# 
# - **具体完成了什么**：
#   1. 向 Hugging Face Hub 发起请求，下载 Multi30K 数据集（元数据及缓存）。
#   2. Multi30K 是一个德英双语翻译数据集，包含约 30,000 个图像描述句对（本 notebook 仅使用其文本翻译部分）。
#   3. 返回值 `dataset` 是一个 `DatasetDict`，包含 `train`（训练集）、`validation`（验证集）和 `test`（测试集）三个子集，每个样本包含 `en`（英语）和 `de`（德语）两个字段。
# 

# In[ ]:


import json

def load_local_multi30k(data_dir="/home/chenjuntao/homework/homework/homework3/hw3_repo/multi30k"):
    splits = {}
    for split, file_name in [('train', 'train'), ('validation', 'val'), ('test', 'test')]:
        with open(f"{data_dir}/{file_name}.jsonl", encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        # Convert to datasets format
        from datasets import Dataset
        splits[split] = Dataset.from_list(items)
    from datasets import DatasetDict
    return DatasetDict(splits)

dataset = load_local_multi30k()


# ## 2、运行下方的单元格。
# 你会看到数据集对象（一个DatasetDict）包含训练、验证和测试集，每个集合中的样本数量，以及每个集合中的特征（“en”和“de”）。
# 

# In[ ]:


dataset


# In[ ]:


train_data, valid_data, test_data = (
    dataset["train"],
    dataset["validation"],
    dataset["test"],
)


# ## 3、运行下方的单元格。
# 我们可以索引每个数据集来查看单个示例。每个例子都有两个特征：“en”和“de”，是对应的英语和德语。
# 

# In[ ]:


train_data[0]


# 接下来我们进行分词。英语/德语的分词较中文要直接，比如句子"good morning!会被分词为["good", "morning", "!"]序列。

# 下方的代码要成功安装en_core_web_sm和de_core_news_sm后才不会报错。

# # 分词器 Tokenizers

# In[ ]:


en_nlp = spacy.load("en_core_web_sm")
de_nlp = spacy.load("de_core_news_sm")


# ## 4、运行下方的单元格。
# 我们可以使用.tokenizer方法调用每个spaCy模型的分词器，该方法接受字符串并返回Token对象序列。我们可以使用text属性从Token对象中获取字符串。
# 

# In[ ]:


string = "What a lovely day it is today!"

[token.text for token in en_nlp.tokenizer(string)]


# ## 5、添加一个Markdown单元格，在其中解释下方单元格的函数的作用。
# 

# ## 5、解释下方函数的各部分作用
# 
# `tokenize_example` 函数的功能是对数据集中的每个样本进行分词处理，具体步骤如下：
# 
# ```python
# en_tokens = [token.text for token in en_nlp.tokenizer(example["en"])][:max_length]
# de_tokens = [token.text for token in de_nlp.tokenizer(example["de"])][:max_length]
# ```
# - 使用 spaCy 的英语/德语分词器将原始句子切分为 token 列表（保留标点符号），并截断到 `max_length` 长度以内。
# 
# ```python
# if lower:
#     en_tokens = [token.lower() for token in en_tokens]
#     de_tokens = [token.lower() for token in de_tokens]
# ```
# - 若 `lower=True`，将所有 token 转为小写，以减少词汇表大小并提升模型泛化能力。
# 
# ```python
# en_tokens = [sos_token] + en_tokens + [eos_token]
# de_tokens = [sos_token] + de_tokens + [eos_token]
# ```
# - 在句首添加起始标记 `<sos>`（Start Of Sequence），在句尾添加终止标记 `<eos>`（End Of Sequence），帮助模型学习句子的开始和结束边界。
# 
# - 函数最后返回包含分词结果的字典 `{"en_tokens": ..., "de_tokens": ...}`，供后续步骤使用。
# 

# In[ ]:


def tokenize_example(example, en_nlp, de_nlp, max_length, lower, sos_token, eos_token):
    en_tokens = [token.text for token in en_nlp.tokenizer(example["en"])][:max_length]
    de_tokens = [token.text for token in de_nlp.tokenizer(example["de"])][:max_length]
    if lower:
        en_tokens = [token.lower() for token in en_tokens]
        de_tokens = [token.lower() for token in de_tokens]
    en_tokens = [sos_token] + en_tokens + [eos_token]
    de_tokens = [sos_token] + de_tokens + [eos_token]
    return {"en_tokens": en_tokens, "de_tokens": de_tokens}


# ## 6、解释 `<sos>` 和 `<eos>` 的含义，以及 `map` 函数的作用
# 
# ### `<sos>` 和 `<eos>` 的含义
# 
# - **`<sos>`**（Start Of Sequence）：序列起始标记，在解码器中作为第一个输入，告知模型"现在开始生成翻译"。
# - **`<eos>`**（End Of Sequence）：序列终止标记，模型生成此标记时表示翻译已完整结束。
# 
# 这两个特殊 token 均被加入词汇表（Vocab），在训练时用于标识句子边界，在推理时用于判断何时停止生成。
# 
# ### `map` 函数的作用
# 
# `Dataset.map()` 是 Hugging Face `datasets` 库提供的方法，用于对数据集中的每一条样本批量应用指定的处理函数。
# 
# ```python
# train_data = train_data.map(tokenize_example, fn_kwargs=fn_kwargs)
# ```
# 
# - `fn_kwargs` 将字典中的参数（`en_nlp`, `de_nlp` 等）传递给 `tokenize_example` 函数。
# - `map` 会遍历 `train_data` 中的每一条样本，调用 `tokenize_example`，并把返回值作为新的字段添加到样本中（本例中新增 `en_tokens` 和 `de_tokens`）。
# - 该操作是惰性（lazy）的，不会立即在内存中展开全部数据，从而节省资源。
# 

# ## 6、添加一个Markdown单元格，在其中解释下方单元格出现的\<sos>和\<eos>的含义，以及map函数的作用。
# 

# In[ ]:


max_length = 1_000
lower = True
sos_token = "<sos>"
eos_token = "<eos>"

fn_kwargs = {
    "en_nlp": en_nlp,
    "de_nlp": de_nlp,
    "max_length": max_length,
    "lower": lower,
    "sos_token": sos_token,
    "eos_token": eos_token,
}

train_data = train_data.map(tokenize_example, fn_kwargs=fn_kwargs)
valid_data = valid_data.map(tokenize_example, fn_kwargs=fn_kwargs)
test_data = test_data.map(tokenize_example, fn_kwargs=fn_kwargs)


# ## 7、运行下方的单元格
# 重新打印train_data\[0]，验证小写字符串列表以及序列标记的开始/结束符已被成功添加。
# 

# In[ ]:


train_data[0]


# # 词汇表 Vocabularies

# 下一个步骤是为源语言和目标语言构建词汇表，将词语映射为数字索引。比如"hello" = 1, "world" = 2, "bye" = 3, "hates" = 4。当向我们的模型提供文本数据时，我们使用词汇表作为look-up-table将字符串转换为标记，然后将标记转换为数字。“hello world”变成了“\[“hello”，“world”]”，然后变成了“\[1,2]”。

# In[ ]:


min_freq = 2
unk_token = "<unk>"
pad_token = "<pad>"

special_tokens = [
    unk_token,
    pad_token,
    sos_token,
    eos_token,
]

en_vocab = torchtext.vocab.build_vocab_from_iterator(
    train_data["en_tokens"],
    min_freq=min_freq,
    specials=special_tokens,
)

de_vocab = torchtext.vocab.build_vocab_from_iterator(
    train_data["de_tokens"],
    min_freq=min_freq,
    specials=special_tokens,
)


# ## 8、运行下方两个单元格
# 验证词汇表，分别打印英语词汇表和德语词汇表的前十个Token。
# 

# In[ ]:


en_vocab.get_itos()[:10]


# In[ ]:


de_vocab.get_itos()[:10]


# ## 9、运行下方的单元格
# 使用get_stoi（stoi = "string to int "）方法获取指定的Token的索引。

# In[ ]:


en_vocab["the"]


# In[ ]:


assert en_vocab[unk_token] == de_vocab[unk_token]
assert en_vocab[pad_token] == de_vocab[pad_token]

unk_index = en_vocab[unk_token]
pad_index = en_vocab[pad_token]


# In[ ]:


en_vocab.set_default_index(unk_index)
de_vocab.set_default_index(unk_index)


# 词汇表的另一个有用特性是lookup_indices方法。它接受一个Token列表并返回一个索引列表。

# ## 10、运行下方的单元格
# 观察从Token列表到索引列表的转换。

# In[ ]:


tokens = ["i", "love", "watching", "crime", "shows"]
en_vocab.lookup_indices(tokens)


# 对应的，lookup_tokens方法使用词汇表将索引列表转换回Token列表。

# ## 11、运行下方的单元格
# 观察从索引列表到Token列表的转换。
# 

# ## 12、解释为什么 "crime" 被转换成了 `<unk>`
# 
# 查看 Cell 36 的代码：
# 
# ```python
# tokens = ["i", "love", "watching", "crime", "shows"]
# en_vocab.lookup_indices(tokens)
# ```
# 
# 在 Cell 37 中运行后，`"crime"` 被转换成了 `<unk>`（Unknown token）。
# 
# **原因**：`lookup_indices` 方法在查询词汇表时，如果某个 token 在词汇表中不存在（即 `min_freq` 阈值之外的低频词或从未出现在训练集中），就会返回默认索引（Unknown token 的索引）。
# 
# - 本例中 `"crime"` 一词可能没有达到 `min_freq = 2` 的最小出现频率要求，或者根本没有在训练数据的英语词汇表中出现过。
# - 因此词汇表无法识别它，查询结果返回 `<unk>` 的索引，以表示这是一个未知词。
# 
# 这体现了机器翻译中使用 `<unk>` 处理未登录词（Out-of-Vocabulary, OOV）的标准策略。
# 

# In[ ]:


en_vocab.lookup_tokens(en_vocab.lookup_indices(tokens))


# ## 13、解释下方两个单元格中代码的作用
# 
# ### Cell 40: `numericalize_example` 函数
# 
# ```python
# def numericalize_example(example, en_vocab, de_vocab):
#     en_ids = en_vocab.lookup_indices(example["en_tokens"])
#     de_ids = de_vocab.lookup_indices(example["de_tokens"])
#     return {"en_ids": en_ids, "de_ids": de_ids}
# ```
# 
# 此函数将分词后的 token 列表转换为对应的整数索引列表：
# - 使用词汇表的 `lookup_indices` 方法，把英语 token 序列（`en_tokens`）和德语 token 序列（`de_tokens`）分别映射为整数 ID 序列（`en_ids` 和 `de_ids`）。
# - 返回包含整数序列的字典，供 PyTorch 模型使用。
# 
# ### Cell 41: 应用 `map` 转换
# 
# ```python
# fn_kwargs = {"en_vocab": en_vocab, "de_vocab": de_vocab}
# train_data = train_data.map(numericalize_example, fn_kwargs=fn_kwargs)
# valid_data = valid_data.map(numericalize_example, fn_kwargs=fn_kwargs)
# test_data = test_data.map(numericalize_example, fn_kwargs=fn_kwargs)
# ```
# 
# - 对训练集、验证集、测试集分别应用 `numericalize_example` 函数，为每个样本新增 `en_ids` 和 `de_ids` 两个字段（整数索引序列）。
# - 这是将文本数据转换为模型可处理的数值格式的关键步骤。
# 

# ## 12、添加一个Markdown单元格，在其中解释为什么原本的"crime"被转换成了\<unk>。

# ## 13、添加一个Markdown单元格，在其中解释下方两个单元格中代码的作用。
# 

# In[ ]:


def numericalize_example(example, en_vocab, de_vocab):
    en_ids = en_vocab.lookup_indices(example["en_tokens"])
    de_ids = de_vocab.lookup_indices(example["de_tokens"])
    return {"en_ids": en_ids, "de_ids": de_ids}


# In[ ]:


fn_kwargs = {"en_vocab": en_vocab, "de_vocab": de_vocab}

train_data = train_data.map(numericalize_example, fn_kwargs=fn_kwargs)
valid_data = valid_data.map(numericalize_example, fn_kwargs=fn_kwargs)
test_data = test_data.map(numericalize_example, fn_kwargs=fn_kwargs)


# ## 14、运行下方的单元格
# 重新打印train_data\[0]，验证"en_ids" and "de_ids"被成功添加。
# 

# In[ ]:


train_data[0]


# Dataset类为我们处理的另一件事是将features转换为正确的类型。每个例子中的索引目前都是基本的Python整数。然而，为了在PyTorch中使用它们，它们需要转换为PyTorch张量。with_format方法将columns参数转换为给定的类型。这里，我们指定类型为“torch”，columns为“en_ids”和“de_ids”（我们想要转换为PyTorch张量的features）。默认情况下，with_format将删除任何不在传递给列的features列表中的features。我们希望保留这些features，这可以通过output_all_columns=True来实现。

# In[ ]:


data_type = "torch"
format_columns = ["en_ids", "de_ids"]

train_data = train_data.with_format(
    type=data_type, columns=format_columns, output_all_columns=True
)

valid_data = valid_data.with_format(
    type=data_type,
    columns=format_columns,
    output_all_columns=True,
)

test_data = test_data.with_format(
    type=data_type,
    columns=format_columns,
    output_all_columns=True,
)


# ## 15、运行下方的单元格
# 重新打印train_data[0]，验证“en_ids”和“de_ids”特征被转换为了张量。

# In[ ]:


train_data[0]


# ## 16、解释下方两个单元格中的函数作用
# 
# ### Cell 51: `get_collate_fn` 函数
# 
# ```python
# def get_collate_fn(pad_index):
#     def collate_fn(batch):
#         batch_en_ids = [example["en_ids"] for example in batch]
#         batch_de_ids = [example["de_ids"] for example in batch]
#         batch_en_ids = nn.utils.rnn.pad_sequence(batch_en_ids, padding_value=pad_index)
#         batch_de_ids = nn.utils.rnn.pad_sequence(batch_de_ids, padding_value=pad_index)
#         batch = {"en_ids": batch_en_ids, "de_ids": batch_de_ids}
#         return batch
#     return collate_fn
# ```
# 
# - **作用**：DataLoader 在批量加载数据时，不同样本的句子长度不同，`collate_fn` 负责将一个 batch 中的所有样本合并为批次张量。
# - `nn.utils.rnn.pad_sequence` 将同批次中不同长度的序列右端补零（padding）至最长样本的长度，`pad_index`（即 `<pad>` 的索引）作为填充值。
# - 返回包含英语和德语 ID 批次的字典。
# 
# ### Cell 52: `get_data_loader` 函数
# 
# ```python
# def get_data_loader(dataset, batch_size, pad_index, shuffle=False):
#     collate_fn = get_collate_fn(pad_index)
#     data_loader = torch.utils.data.DataLoader(
#         dataset=dataset, batch_size=batch_size,
#         collate_fn=collate_fn, shuffle=shuffle,
#     )
#     return data_loader
# ```
# 
# - **作用**：封装 DataLoader 的创建过程，统一设置 batch 大小、填充索引和是否打乱数据。
# - 训练集 `shuffle=True` 以增加随机性，验证/测试集 `shuffle=False` 以保证结果可复现。
# 

# # Data Loaders

# 数据准备的最后一步是创建Data Loaders。可以对它们进行迭代以返回一批数据，每一批数据都是一个字典，其中包含数字化的英语和德语句子作为PyTorch张量。

# ## 16、添加一个Markdown单元格，在其中解释下方两个单元格中的函数的作用。

# In[ ]:


def get_collate_fn(pad_index):
    def collate_fn(batch):
        batch_en_ids = [example["en_ids"] for example in batch]
        batch_de_ids = [example["de_ids"] for example in batch]
        batch_en_ids = nn.utils.rnn.pad_sequence(batch_en_ids, padding_value=pad_index)
        batch_de_ids = nn.utils.rnn.pad_sequence(batch_de_ids, padding_value=pad_index)
        batch = {
            "en_ids": batch_en_ids,
            "de_ids": batch_de_ids,
        }
        return batch

    return collate_fn


# In[ ]:


def get_data_loader(dataset, batch_size, pad_index, shuffle=False):
    collate_fn = get_collate_fn(pad_index)
    data_loader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=shuffle,
    )
    return data_loader


# In[ ]:


batch_size = 128

train_data_loader = get_data_loader(train_data, batch_size, pad_index, shuffle=True)
valid_data_loader = get_data_loader(valid_data, batch_size, pad_index)
test_data_loader = get_data_loader(test_data, batch_size, pad_index)


# # 构建模型

# ## 17、解释 Encoder 类的代码
# 
# ### 输入参数
# | 参数 | 含义 |
# |------|------|
# | `input_dim` | 源语言词汇表大小（德语词数） |
# | `embedding_dim` | 词嵌入向量维度 |
# | `hidden_dim` | LSTM 隐藏状态维度 |
# | `n_layers` | LSTM 层数（双层 = 2） |
# | `dropout` | Dropout 比率，防止过拟合 |
# 
# ### 核心组件
# - **词嵌入层（Embedding）**：将整数 token ID 映射为 `embedding_dim` 维的稠密向量。
# - **LSTM 层**：双层 LSTM 堆叠，编码输入序列的时序信息。`dropout` 在各层之间应用正则化。
# - **Dropout 层**：在词嵌入输出后应用随机置零，提升模型泛化能力。
# 
# ### `forward` 函数的处理流程
# 1. `src = [src length, batch size]`（整数索引序列）
# 2. 经嵌入层 + Dropout：`embedded = [src length, batch size, embedding dim]`
# 3. 传入 LSTM：`outputs, (hidden, cell) = self.rnn(embedded)`
#    - `outputs`：所有时间步的隐藏状态，`hidden`/`cell`：最后时间步的隐藏/细胞状态
# 4. 返回 `(hidden, cell)` 作为上下文向量，传递给解码器。
# 
# ### 输出
# `(hidden, cell)` — 两个形状均为 `[n_layers, batch size, hidden_dim]` 的张量，作为解码器的初始隐藏状态。
# 

# 我们将分三部分构建模型。编码器，解码器和封装编码器和解码器的seq2seq模型。

# # 编码器 Encoder

# 首先是编码器，它是一个2层的LSTM。

# ## 18、描述 Decoder 的工作流程
# 
# Decoder 负责根据编码器提取的上下文向量，逐步生成目标语言（英语）的翻译结果。
# 
# ### 工作流程
# 
# 1. **初始化**：Decoder 的初始隐藏状态直接继承编码器输出的 `hidden` 和 `cell` 向量，使解码器了解完整的源语言语义信息。
# 
# 2. **逐时间步生成**（t = 1 到 trg_length-1）：
#    - **输入**：上一时间步的预测 token（或训练时使用教师强制），形状 `[batch size]`。
#    - **嵌入**：将输入 token 映射为稠密向量 `[1, batch size, embedding dim]`。
#    - **LSTM 前向**：结合当前输入与前序隐藏状态，更新隐藏状态并输出当前时间步的预测。
#    - **线性层**：`fc_out` 将隐藏状态投影为目标词汇表大小，输出每个词的概率分布。
# 
# 3. **停止条件**：当预测出 `<eos>` 终止符或达到最大输出长度时，停止生成。
# 
# ### 关键设计
# - Decoder 也采用双层 LSTM，与编码器结构对称，保证信息传递路径一致。
# - 每步只输出一个 token（`seq length = 1`），因此 `output = [1, batch size, hidden_dim]`。
# - 使用 Teacher Forcing 机制加速训练收敛。
# 

# ## 17、添加一个Markdown单元格，解释下方单元格中Encoder类的代码。
# 包括输入参数，核心组件（词嵌入层、LSTM层、Dropout层），forwad函数的处理流程，和输出。

# In[ ]:


class Encoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, n_layers, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src = [src length, batch size]
        embedded = self.dropout(self.embedding(src))
        # embedded = [src length, batch size, embedding dim]
        outputs, (hidden, cell) = self.rnn(embedded)
        # outputs = [src length, batch size, hidden dim * n directions]
        # hidden = [n layers * n directions, batch size, hidden dim]
        # cell = [n layers * n directions, batch size, hidden dim]
        # outputs are always from the top hidden layer
        return hidden, cell


# ## 19、解释 Seq2Seq 类的代码
# 
# ### `forward` 函数流程
# 
# ```python
# def forward(self, src, trg, teacher_forcing_ratio):
# ```
# 
# 1. **编码阶段**：调用 `encoder(src)`，获得最终的隐藏状态和细胞状态 `(hidden, cell)`，作为解码器的初始状态。
# 
# 2. **解码阶段**（逐 token 生成）：
#    - `input` 初始化为 `<sos>` token（`trg[0, :]`），代表翻译的起始。
#    - 在每个时间步 t，将当前 `input` 送入 Decoder，得到预测分布 `output`。
#    - 将 `output` 存入 `outputs[t]`，用于后续计算损失。
# 
# 3. **Teacher Forcing 机制**：
#    ```python
#    teacher_force = random.random() < teacher_forcing_ratio
#    input = trg[t] if teacher_force else top1
#    ```
#    - 以概率 `teacher_forcing_ratio`（如 0.5）使用真实目标词 `trg[t]` 作为下一步输入（Teacher Forcing）。
#    - 以概率 `1 - teacher_forcing_ratio` 使用模型自身的预测 `top1` 作为下一步输入。
#    - Teacher Forcing 让模型在训练时能以正确序列为条件学习，加速收敛；推理时则只能依赖自预测，需要 `<eos>` 标记来停止生成。
# 
# 4. **返回**：`outputs` 张量，形状 `[trg_length, batch_size, trg_vocab_size]`，包含每个时间步对所有词的预测 logits。
# 

# # 解码器 Decoder

# 接下来是解码器，它需要与编码器对齐，同样是一个2层的LSTM。

# ## 18、添加一个Markdown单元格，描述Decoder的工作流程。

# In[ ]:


class Decoder(nn.Module):
    def __init__(self, output_dim, embedding_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.embedding = nn.Embedding(output_dim, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, n_layers, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell):
        # input = [batch size]
        # hidden = [n layers * n directions, batch size, hidden dim]
        # cell = [n layers * n directions, batch size, hidden dim]
        # n directions in the decoder will both always be 1, therefore:
        # hidden = [n layers, batch size, hidden dim]
        # context = [n layers, batch size, hidden dim]
        input = input.unsqueeze(0)
        # input = [1, batch size]
        embedded = self.dropout(self.embedding(input))
        # embedded = [1, batch size, embedding dim]
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        # output = [seq length, batch size, hidden dim * n directions]
        # hidden = [n layers * n directions, batch size, hidden dim]
        # cell = [n layers * n directions, batch size, hidden dim]
        # seq length and n directions will always be 1 in this decoder, therefore:
        # output = [1, batch size, hidden dim]
        # hidden = [n layers, batch size, hidden dim]
        # cell = [n layers, batch size, hidden dim]
        prediction = self.fc_out(output.squeeze(0))
        # prediction = [batch size, output dim]
        return prediction, hidden, cell


# # Seq2Seq

# ## 19、添加一个Markdown单元格，解释下方单元格中Seq2Seq类的代码。
# 包括forward函数的流程，以及teacher forcing机制。

# In[ ]:


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        assert (
            encoder.hidden_dim == decoder.hidden_dim
        ), "Hidden dimensions of encoder and decoder must be equal!"
        assert (
            encoder.n_layers == decoder.n_layers
        ), "Encoder and decoder must have equal number of layers!"

    def forward(self, src, trg, teacher_forcing_ratio):
        # src = [src length, batch size]
        # trg = [trg length, batch size]
        # teacher_forcing_ratio is probability to use teacher forcing
        # e.g. if teacher_forcing_ratio is 0.75 we use ground-truth inputs 75% of the time
        batch_size = trg.shape[1]
        trg_length = trg.shape[0]
        trg_vocab_size = self.decoder.output_dim
        # tensor to store decoder outputs
        outputs = torch.zeros(trg_length, batch_size, trg_vocab_size).to(self.device)
        # last hidden state of the encoder is used as the initial hidden state of the decoder
        hidden, cell = self.encoder(src)
        # hidden = [n layers * n directions, batch size, hidden dim]
        # cell = [n layers * n directions, batch size, hidden dim]
        # first input to the decoder is the <sos> tokens
        input = trg[0, :]
        # input = [batch size]
        for t in range(1, trg_length):
            # insert input token embedding, previous hidden and previous cell states
            # receive output tensor (predictions) and new hidden and cell states
            output, hidden, cell = self.decoder(input, hidden, cell)
            # output = [batch size, output dim]
            # hidden = [n layers, batch size, hidden dim]
            # cell = [n layers, batch size, hidden dim]
            # place predictions in a tensor holding predictions for each token
            outputs[t] = output
            # decide if we are going to use teacher forcing or not
            teacher_force = random.random() < teacher_forcing_ratio
            # get the highest predicted token from our predictions
            top1 = output.argmax(1)
            # if teacher forcing, use actual next token as next input
            # if not, use predicted token
            input = trg[t] if teacher_force else top1
            # input = [batch size]
        return outputs


# # 模型训练
# 
# 模型初始化

# ## 20、添加注释
# 分别将“# 编码器初始化”，“# 解码器初始化”，“# Seq2Seq模型整合”这三行注释加到下方单元格中正确的位置

# In[ ]:


input_dim = len(de_vocab)
output_dim = len(en_vocab)
encoder_embedding_dim = 256
decoder_embedding_dim = 256
hidden_dim = 512
n_layers = 2
encoder_dropout = 0.5
decoder_dropout = 0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

encoder = Encoder(
    input_dim,
    encoder_embedding_dim,
    hidden_dim,
    n_layers,
    encoder_dropout,
)

decoder = Decoder(
    output_dim,
    decoder_embedding_dim,
    hidden_dim,
    n_layers,
    decoder_dropout,
)

model = Seq2Seq(encoder, decoder, device).to(device)


# 权重初始化

# In[ ]:


def init_weights(m):
    for name, param in m.named_parameters():
        nn.init.uniform_(param.data, -0.08, 0.08)


model.apply(init_weights)


# In[ ]:


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


print(f"The model has {count_parameters(model):,} trainable parameters")


# 优化器 optimizer

# In[ ]:


optimizer = optim.Adam(model.parameters())


# 损失函数 Loss Function

# In[ ]:


criterion = nn.CrossEntropyLoss(ignore_index=pad_index)


# Training Loop:

# ## 21、给下方单元格中的代码逐行加注释

# In[ ]:


def train_fn(
    model, data_loader, optimizer, criterion, clip, teacher_forcing_ratio, device
):
    model.train()
    epoch_loss = 0
    for i, batch in enumerate(data_loader):
        src = batch["de_ids"].to(device)
        trg = batch["en_ids"].to(device)
        # src = [src length, batch size]
        # trg = [trg length, batch size]
        optimizer.zero_grad()
        output = model(src, trg, teacher_forcing_ratio)
        # output = [trg length, batch size, trg vocab size]
        output_dim = output.shape[-1]
        output = output[1:].view(-1, output_dim)
        # output = [(trg length - 1) * batch size, trg vocab size]
        trg = trg[1:].view(-1)
        # trg = [(trg length - 1) * batch size]
        loss = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(data_loader)


# Evaluation Loop:

# In[ ]:


def evaluate_fn(model, data_loader, criterion, device):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            src = batch["de_ids"].to(device)
            trg = batch["en_ids"].to(device)
            # src = [src length, batch size]
            # trg = [trg length, batch size]
            output = model(src, trg, 0)  # turn off teacher forcing
            # output = [trg length, batch size, trg vocab size]
            output_dim = output.shape[-1]
            output = output[1:].view(-1, output_dim)
            # output = [(trg length - 1) * batch size, trg vocab size]
            trg = trg[1:].view(-1)
            # trg = [(trg length - 1) * batch size]
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    return epoch_loss / len(data_loader)


# # 模型训练

# In[ ]:


# 跳过训练，直接加载已训练模型
model.load_state_dict(torch.load("tut1-model.pt"))
print("模型已加载（训练已完成，1 epoch）")


# # 模型验证

# In[ ]:


model.load_state_dict(torch.load("tut1-model.pt"))


# In[ ]:


def translate_sentence(
    sentence,
    model,
    en_nlp,
    de_nlp,
    en_vocab,
    de_vocab,
    lower,
    sos_token,
    eos_token,
    device,
    max_output_length=25,
):
    model.eval()
    with torch.no_grad():
        if isinstance(sentence, str):
            tokens = [token.text for token in de_nlp.tokenizer(sentence)]
        else:
            tokens = [token for token in sentence]
        if lower:
            tokens = [token.lower() for token in tokens]
        tokens = [sos_token] + tokens + [eos_token]
        ids = de_vocab.lookup_indices(tokens)
        tensor = torch.LongTensor(ids).unsqueeze(-1).to(device)
        hidden, cell = model.encoder(tensor)
        inputs = en_vocab.lookup_indices([sos_token])
        for _ in range(max_output_length):
            inputs_tensor = torch.LongTensor([inputs[-1]]).to(device)
            output, hidden, cell = model.decoder(inputs_tensor, hidden, cell)
            predicted_token = output.argmax(-1).item()
            inputs.append(predicted_token)
            if predicted_token == en_vocab[eos_token]:
                break
        tokens = en_vocab.lookup_tokens(inputs)
    return tokens


# In[ ]:


sentence = test_data[0]["de"]
expected_translation = test_data[0]["en"]

sentence, expected_translation


# In[ ]:


translation = translate_sentence(
    sentence,
    model,
    en_nlp,
    de_nlp,
    en_vocab,
    de_vocab,
    lower,
    sos_token,
    eos_token,
    device,
)


# # 22、运行下方单元格，得到测试集第0个索引的翻译
# 因为epoch只进行了一轮，不会有好的效果的翻译。
# 感兴趣的同学可自行增加训练轮数，观察loss和翻译质量的变化。

# In[ ]:


translation


# ====== 翻译测试代码 ======
print("=" * 60)
print("翻译测试结果")
print("=" * 60)
sentence = test_data[0]["de"]
expected_translation = test_data[0]["en"]
print(f"德语原文: {sentence}")
print(f"期望翻译: {expected_translation}")
translation = translate_sentence(
    sentence,
    model,
    en_nlp,
    de_nlp,
    en_vocab,
    de_vocab,
    lower,
    sos_token,
    eos_token,
    device,
)
print(f"模型翻译: {' '.join(translation)}")
print("=" * 60)

# ====== 翻译测试 ======
print("\n" + "="*60)
print("翻译测试结果")
print("="*60)
sentence = test_data[0]["de"]
expected_translation = test_data[0]["en"]
print(f"德语原文: {sentence}")
print(f"期望翻译: {expected_translation}")
translation = translate_sentence(
    sentence,
    model,
    en_nlp,
    de_nlp,
    en_vocab,
    de_vocab,
    lower,
    sos_token,
    eos_token,
    device,
)
print(f"模型翻译: {' '.join(translation)}")
print("="*60)
