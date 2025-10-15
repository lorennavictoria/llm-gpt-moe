import torch
import torch.nn as nn
from .gpt2_baseline import LayerNorm, MultiHeadAttention, SwiGLU

class MoEFeedForward(nn.Module):
    """GPT-OSS-MoE Top-1: router softmax, capacidade, dispatch por expert (ordenado por score),
    combine ponderado e KL aux loss para balanceamento."""
    def __init__(self, dim, hidden_dim, n_experts=4, top_k=1, capacity_factor=1.25, drop_rate=0.0):
        super().__init__()
        assert top_k == 1, "Implementação Top-1"
        self.n_experts = n_experts
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(dim, n_experts, bias=True)
        self.experts = nn.ModuleList([SwiGLU(dim, hidden_dim) for _ in range(n_experts)])
        self.drop = nn.Dropout(drop_rate)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, T, D = x.shape
        logits = self.router(x)               # (B, T, E)
        probs = self.softmax(logits)          # (B, T, E)
        top1_prob, top1_idx = probs.max(dim=-1)  # (B, T)

        total_tokens = B * T
        cap = int(self.capacity_factor * total_tokens / self.n_experts) + 1

        outputs = torch.zeros_like(x)
        loads = torch.zeros(self.n_experts, device=x.device)

        # processa por expert
        for e in range(self.n_experts):
            mask = (top1_idx == e)
            if not mask.any():
                continue
            idxs = mask.nonzero(as_tuple=False)   # (n_e, 2)
            scores_e = top1_prob[idxs[:,0], idxs[:,1]]
            order = torch.argsort(scores_e, descending=True)
            idxs = idxs[order[:cap]]
            loads[e] = idxs.size(0)

            x_e = x[idxs[:,0], idxs[:,1], :]      # (n_e, D)
            y_e = self.experts[e](x_e)            # (n_e, D)
            w = top1_prob[idxs[:,0], idxs[:,1]].unsqueeze(-1)  # (n_e,1)
            y_e = self.drop(y_e) * w
            outputs[idxs[:,0], idxs[:,1], :] = y_e

        # KL para uniforme (balanceamento)
        p = loads / (loads.sum() + 1e-8)
        u = torch.full_like(p, 1.0 / self.n_experts)
        aux_loss = torch.sum(p * (torch.log(p + 1e-8) - torch.log(u)))

        return outputs, aux_loss, loads

class TransformerBlockMoE(nn.Module):
    def __init__(self, cfg, moe_cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg['emb_dim'], d_out=cfg['emb_dim'],
            context_length=cfg['context_length'], dropout=cfg['drop_rate'],
            num_heads=cfg['n_heads'], qkv_bias=cfg.get('qkv_bias', False),
            rope=cfg.get('rope', False),
        )
        self.ff = MoEFeedForward(
            dim=cfg['emb_dim'], hidden_dim=4 * cfg['emb_dim'],
            n_experts=moe_cfg['n_experts'], top_k=moe_cfg['top_k'],
            capacity_factor=moe_cfg['capacity_factor'], drop_rate=cfg['drop_rate']
        )
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.drop = nn.Dropout(cfg['drop_rate'])

    def forward(self, x):
        s = x
        x = self.norm1(x); x = self.att(x); x = self.drop(x); x = x + s
        s = x
        x = self.norm2(x); y, aux, loads = self.ff(x); x = self.drop(y); x = x + s
        return x, aux, loads

class GPTModelMoE(nn.Module):
    def __init__(self, cfg, moe_cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = None if cfg.get('rope', False) else nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.drop = nn.Dropout(cfg['drop_rate'])
        self.blocks = nn.ModuleList([TransformerBlockMoE(cfg, moe_cfg) for _ in range(cfg['n_layers'])])
        self.ln = LayerNorm(cfg['emb_dim'])
        self.head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'], bias=False)
        self.cfg = cfg

    def forward(self, idx):
        B, T = idx.shape
        if self.pos_emb is None:
            x = self.tok_emb(idx)
        else:
            pos = torch.arange(T, device=idx.device)
            x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        aux_total = 0.0
        all_loads = []
        for blk in self.blocks:
            x, aux, loads = blk(x)
            aux_total = aux_total + aux
            all_loads.append(loads)
        x = self.ln(x)
        logits = self.head(x)
        layer_loads = torch.stack(all_loads, dim=0) if all_loads else torch.empty(0, device=x.device)
        return logits, aux_total, layer_loads
