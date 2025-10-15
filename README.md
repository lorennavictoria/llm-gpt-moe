# llm-moe-pt

Comparação entre **GPT-2 baseline** (8–12 camadas, 100–200M) e **GPT-OSS-MoE** (Top-1, 4 experts) em PT-BR.
Inclui perplexidade, tokens/s, pico de GPU, geração qualitativa e curvas de convergência.

## Requisitos
Python 3.10+, PyTorch 2.x, `pip install -r requirements.txt`

## Dados (Gutenberg PT, 100 livros)
```bash
python scripts/fetch_gutenberg_pt.py
```

## Executar
```bash
# Baseline
python src/train.py --config configs/baseline.yaml

# MoE
python src/train.py --config configs/moe.yaml
```

## Saídas
- `results/metrics/*_metrics.json` — métricas (test_ppl, avg_tps, peak_mem_gb)
- `results/plots/*_convergence.png` — curvas treino/val
- `results/generations/*_generations.json` — amostras de geração
- **MoE**: `results/metrics/*_expert_load.csv` — carga média por expert

## Notas
- Ambos os modelos usam **tiktoken (gpt2)** e **mesmo context_length** para comparação justa.
- Habilite `rope: true` nas configs se quiser testar RoPE.
- MLP pode ser `"gelu"` ou `"swiglu"` (default).
