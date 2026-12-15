# Híbridos em LLMs: Transformers & State Space Models (SSMs)

> **Trabalho de Conclusão de Curso (TCC)** + artigo de revisão narrativa comparando arquiteturas híbridas **SSM–Transformer** em escala controlada (~50M parâmetros ativos, excluindo embeddings).

Este repositório documenta e implementa experimentos para investigar o trade-off entre **capacidade de memória sequencial** (blocos Mamba-2 / SSM) e **atenção global** (blocos GQA / Transformer) em tarefas de modelagem de linguagem.

---

## Variantes Experimentais

| Variante | Razão (M:A) | Padrão (12 blocos) | Referência |
| :--- | :--- | :--- | :--- |
| `attn_only` | `0:12` | `AAAAAAAAAAAA` | Transformer puro (GPT) |
| `hybrid_3_1` | `3:1` | `MMMAMMMAMMMA` | Jamba (AI21 Labs) |
| `hybrid_5_1` | `5:1` | `MMMMMAMMMMMA` | Intermediário |
| `hybrid_7_1` | `7:1` | `MMMMMMMAMMMM` | Nemotron-H (~8% atenção) |
| `ssm_only` | `12:0` | `MMMMMMMMMMMM` | SSM puro (Mamba-2) |

- **M**: Bloco Mamba-2 (SSM com estado recorrente)
- **A**: Bloco GQA (`n_heads=8`, `n_kv_heads=2`, RoPE)

As variantes compartilham `d_model` e têm sua paridade de parâmetros (~50M ativos, tolerância ±5%) garantida via `d_ff` dual (`d_ff` para atenção e `d_ff_mamba` para SSM) validada por `check_parity.py`.

---

## Estrutura do Projeto

```text
├── config.py           # ModelConfig, TrainConfig, VARIANTS e resolve_variant()
├── blocks.py           # GQABlock, MambaBlock (switch kernels/torch), RMSNorm, MLP
├── model.py            # HybridModel e HybridStack (init escalado por profundidade)
├── setup_env.py        # Instalação de wheels Mamba-2 ou fallback PyTorch puro
├── check_parity.py     # Validação de paridade ±5% (~50M parâmetros ativos)
├── train.py            # Loop explícito de treino (bf16/fp32, micro-batch adaptativo, resume no Drive)
├── evaluate.py         # Dispatcher de avaliação sobre eval/
├── run_experiments.py  # Orquestração das fases experimentais (Fase A / B / C)
├── plot_results.py     # Geração de gráficos comparativos
├── run_colab.ipynb     # Notebook para execução no Google Colab Pro (T4/L4/A100)
├── data/
│   └── dataloader.py   # Streaming DKYoon/SlimPajama-6B com validação determinística
├── eval/
│   ├── mqar.py         # Multi-Query Associative Recall + selftest
│   ├── perplexity.py   # Perplexidade em conjunto de validação fixo
│   ├── lambada.py      # LAMBADA zero-shot
│   ├── hellaswag.py    # HellaSwag zero-shot
│   └── ruler.py        # Subconjunto RULER (NIAH + variable tracking)
├── CHANGELOG.md        # Histórico detalhado de decisões metodológicas
└── CLAUDE.md           # Contexto técnico e regras do projeto
```

---

## Instalação e Execução

Requer Python 3.10+, PyTorch 2.x e CUDA 12.x.

```bash
pip install -r requirements.txt
python check_parity.py
```

### Fluxo no Google Colab Pro

```python
import setup_env
backend = setup_env.setup()   # 'kernels' (wheel pré-compilada) ou 'torch'

import run_experiments as R
R.phase_a(out_root="/content/drive/MyDrive/ckpts")
R.phase_b("/content/drive/MyDrive/ckpts")
```

### Treino e Avaliação Individual

```python
from train import train
from config import TrainConfig

train("hybrid_3_1", TrainConfig(out_dir="/content/drive/MyDrive/ckpts/hybrid_3_1"))
```

```bash
python evaluate.py --checkpoint .../last.pt --benchmarks perplexity,mqar,lambada
python -m eval.mqar --selftest
```

---

## Decisões Técnicas de Destaque

- **Backend Mamba-2 selecionável** via `MAMBA_BACKEND` (`kernels` | `torch`).
- **Atenção eficiente** via `F.scaled_dot_product_attention` (Flash) com suporte a RoPE ou NoPE.
- **Estabilidade numérica** com `bf16` autocast (fallback `fp32` em T4), `RMSNorm`, `SwiGLU`, *weight tying* e inicialização escalada por profundidade (`1/sqrt(2·n_layers)`).
- **Checkpoints atômicos com resume** para resiliência contra desconexões no Google Colab.
