import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import time

def load_model_and_tokenizer(model_name="EleutherAI/pythia-70m"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    return model, tokenizer

def load_wikitext(split="test", max_samples=200):
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    texts = [x["text"] for x in dataset if len(x["text"].strip()) > 0]
    return texts[:max_samples]

def load_pg19_sample():
    dataset = load_dataset("Geralt-Targaryen/pg19", split="train")
    return dataset[0]["text"]

def compute_ppl(model, tokenizer, text, max_length=2048):
    """滑动窗口方式计算 PPL，避免 OOM"""
    stride = 512
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    seq_len = encodings.input_ids.size(1)
    nlls = []
    prev_end_loc = 0
    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss * trg_len

        nlls.append(neg_log_likelihood)
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    ppl = torch.exp(torch.stack(nlls).sum() / end_loc)
    return ppl.item()

def measure_latency(model, tokenizer, text, max_new_tokens=50):
    """测量 TTFT 和 TPOT"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    start = time.time()
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    ttft = time.time() - start

    past_key_values = outputs.past_key_values
    input_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    tpot_times = []
    for _ in range(max_new_tokens - 1):
        start = time.time()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True
            )
        tpot_times.append(time.time() - start)
        past_key_values = outputs.past_key_values
        input_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    avg_tpot = sum(tpot_times) / len(tpot_times)
    return ttft, avg_tpot

def benchmark_generation(model, tokenizer, text, max_new_tokens=200):
    """
    模拟长文本自回归生成，测量关键性能指标。
    返回：总耗时（秒）、吞吐量（tokens/s）、峰值显存（MB）
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    input_len = inputs.input_ids.shape[1]

    # 清空显存记录
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )
    end_time = time.time()

    total_time = end_time - start_time
    output_tokens = outputs.shape[1] - input_len
    throughput = output_tokens / total_time if total_time > 0 else 0.0

    peak_memory = None
    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return total_time, throughput, peak_memory