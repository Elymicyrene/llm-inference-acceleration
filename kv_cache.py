import torch
import torch.nn.functional as F

def rkv_compress(past_key_values, sink_size=4, window_size=256,
                 keep_ratio=0.9, max_total_len=512):
    """基于余弦相似度的KV缓存去重压缩"""
    new_past = []
    for key, value in past_key_values:
        B, H, T, D = key.shape
        if T <= max_total_len:
            new_past.append((key, value))
            continue
        
        # 保留开头sink token
        sink_len = min(sink_size, T)
        # 保留最近window token
        window_len = min(window_size, T - sink_len)
        mid_len = T - sink_len - window_len
        mid_budget = max_total_len - sink_len - window_len
        
        # 切片
        k_sink = key[:, :, :sink_len, :]
        v_sink = value[:, :, :sink_len, :]
        k_window = key[:, :, -window_len:, :] if window_len > 0 else None
        v_window = value[:, :, -window_len:, :] if window_len > 0 else None
        k_mid = key[:, :, sink_len:sink_len+mid_len, :]
        v_mid = value[:, :, sink_len:sink_len+mid_len, :]
        
        if mid_budget <= 0 or mid_len == 0:
            k_mid = torch.empty(B, H, 0, D, device=key.device)
            v_mid = torch.empty(B, H, 0, D, device=value.device)
        else:
            # 用相邻token的余弦相似度去重
            k_norm = F.normalize(k_mid, dim=-1)
            sim = F.cosine_similarity(k_norm[:, :, :-1, :], k_norm[:, :, 1:, :], dim=-1)
            sim_mean = sim.mean(dim=1)  # [B, T-1]
            
            # 选择相似度低的token（多样性高）
            keep_num = max(mid_budget, int(mid_len * keep_ratio))
            keep_num = min(keep_num, mid_len)
            _, indices = torch.topk(-sim_mean, keep_num, dim=-1)
            indices = indices.sort().values
            
            k_mid = k_mid.index_select(2, indices[0])
            v_mid = v_mid.index_select(2, indices[0])
        
        # 拼接
        tensors_k = [k_sink, k_mid]
        tensors_v = [v_sink, v_mid]
        if k_window is not None:
            tensors_k.append(k_window)
            tensors_v.append(v_window)
        new_key = torch.cat(tensors_k, dim=2)
        new_value = torch.cat(tensors_v, dim=2)
        new_past.append((new_key, new_value))
    
    return tuple(new_past)