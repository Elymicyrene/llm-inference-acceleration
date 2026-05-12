from utils import *
import json
from kvpress import SnapKVPress

model, tokenizer = load_model_and_tokenizer()

# 使用 SnapKV 默认参数初始化（不要传入 max_capacity 等无效参数）
press = SnapKVPress()   # 默认压缩率已设定，可以直接使用

# 将压缩钩子注入模型
press(model)
print("SnapKV model ready. Evaluating...")

# Wikitext PPL
wikitext_texts = load_wikitext(max_samples=50)
ppl_wiki = 0.0
for text in wikitext_texts:
    ppl_wiki += compute_ppl(model, tokenizer, text, max_length=2048)
ppl_wiki /= len(wikitext_texts)

# pg19 长文本（使用 train split 的第一个样本）
pg19_text = load_pg19_sample()
ppl_pg19 = compute_ppl(model, tokenizer, pg19_text, max_length=4096)
ttft, tpot = measure_latency(model, tokenizer, pg19_text[:2000], max_new_tokens=50)

results = {
    "method": "SnapKV",
    "wikitext_ppl": ppl_wiki,
    "pg19_ppl": ppl_pg19,
    "TTFT": ttft,
    "TPOT": tpot
}

with open("snapkv_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("SnapKV done:", results)

