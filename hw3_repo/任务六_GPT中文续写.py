"""
任务六：基于 GPT 的中文文本续写
使用 Hugging Face 的 "uer/gpt2-chinese-cluecorpussmall" 模型（本地加载）
根据学号倒数第一位（1）选取句子开头："当人类第一次踏上火星"
"""

import os
import torch
from transformers import BertTokenizer, GPT2LMHeadModel

# 清除代理
for key in ['ALL_PROXY', 'all_proxy', 'HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy']:
    os.environ.pop(key, None)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 本地模型路径
model_dir = "/home/chenjuntao/homework/homework/homework3/hw3_repo/model_files"

print(f"正在从本地加载模型: {model_dir}")

# 加载 tokenizer（该模型使用 BERT 风格的分词器）
tokenizer = BertTokenizer.from_pretrained(model_dir)

# 加载模型
model = GPT2LMHeadModel.from_pretrained(model_dir)
model = model.to(device)
model.eval()
print("模型加载完成！")

# 学号最后一位为1，对应句子开头
sentence_start = "当人类第一次踏上火星"

print(f"\n{'='*60}")
print(f"续写句子开头: 「{sentence_start}」")
print(f"{'='*60}")

# 文本编码
input_text = sentence_start
input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
print(f"输入 tokens: {input_ids}")
print(f"解码后（原始）: {tokenizer.decode(input_ids[0])}")

# 生成续写
with torch.no_grad():
    output = model.generate(
        input_ids,
        max_length=80,             # 最大生成长度
        num_return_sequences=1,    # 生成一条
        do_sample=True,            # 采样生成
        temperature=0.85,          # 采样温度，控制随机性
        top_k=50,                  # Top-K 采样
        top_p=0.95,               # Nucleus 采样
        repetition_penalty=1.2,    # 重复惩罚
        pad_token_id=tokenizer.sep_token_id,
        eos_token_id=tokenizer.sep_token_id,
    )

generated_text_raw = tokenizer.decode(output[0], skip_special_tokens=True)
# 去掉 [CLS] 和 [SEP] 以及空格
generated_text = generated_text_raw.replace("[CLS]", "").replace("[SEP]", "").replace(" ", "")
print(f"\n续写结果（原始含空格）: {generated_text_raw}")
print(f"\n续写结果（合并后）:\n{generated_text}")
print(f"\n{'='*60}")
