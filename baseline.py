from utils import *
import json

model, tokenizer = load_model_and_tokenizer()
print("Model loaded. Running baseline...")

# Wikitext PPL
wikitext_texts = load_wikitext(max_samples=50)
ppl_wiki = 0.0
for text in wikitext_texts:
    ppl_wiki += compute_ppl(model, tokenizer, text, max_length=2048)
ppl_wiki /= len(wikitext_texts)

# pg19 长文本 PPL + 延迟
pg19_text = load_pg19_sample()
ppl_pg19 = compute_ppl(model, tokenizer, pg19_text, max_length=4096)
ttft, tpot = measure_latency(model, tokenizer, pg19_text[:2000], max_new_tokens=50)

# 新增：长文本生成性能测试
gen_time, throughput, peak_mem = benchmark_generation(model, tokenizer, pg19_text[:2000], max_new_tokens=200)

results = {
    "method": "Dense",
    "wikitext_ppl": ppl_wiki,
    "pg19_ppl": ppl_pg19,
    "TTFT": ttft,
    "TPOT": tpot,
    "generation_time_s": gen_time,
    "throughput_tokens_per_s": throughput,
    "peak_memory_MB": peak_mem
}

with open("baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Baseline done:", results)