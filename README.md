# SteelCast Analytics — Inteligência de Rendimento Metálico, Eficiência Energética & Descarbonização na Siderurgia

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.1%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13%2B-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Standards](https://img.shields.io/badge/Worldsteel-ISO%2050001%20%7C%20CBAM-6366F1?style=for-the-badge)](#2-regras-de-negócio--governança-industrial)
[![PEP 8](https://img.shields.io/badge/PEP%208-Compliant-10B981?style=for-the-badge)](#auditoria-e-certificação-técnica)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_steel_metallurgy_analytics.py)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/steelcast-steelmaking-metallurgy-projeto/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/wendellbarbosacosta-cmyk/steelcast-steelmaking-metallurgy-projeto/actions/workflows/ci.yml)

> **Segmento:** Siderurgia & Aciaria (Aços Planos, Longos & Especiais — BOF / EAF / Lingotamento Contínuo / Laminação) · **Padrões:** Worldsteel Association · Instituto Aço Brasil (IABr) · ISO 50001 · Mecanismo de Ajuste de Carbono na Fronteira (CBAM UE)

---

## 1. Contexto do Problema de Negócio

As usinas siderúrgicas enfrentam pressão simultânea sobre rendimento metálico, custo energético (coque, gás natural e eletricidade EAF) e tarifação internacional de carbono (CBAM europeu). O **SteelCast Analytics** audita **500 linhas siderúrgicas (`STL-12001` a `STL-12500`, `100.574,5 kt/ano`)** nos 5 maiores polos produtores do Brasil para responder a **3 perguntas críticas de negócio**.

---

## 2. Regras de Negócio & Governança Industrial

| Pilar / Regra | Referência | Faixa Elite / Meta | Faixa Moderada | Crítico |
| :--- | :--- | :---: | :---: | :---: |
| **Rendimento Metálico (%)** | Worldsteel | `>= 92,0%` *(Elite)* | `88,0%–91,9%` | `< 88,0%` *(Perda Crítica)* |
| **Intensidade Energética (GJ/t)** | ISO 50001 | `<= 18,5 GJ/t` *(1º Quartil)* | `18,51–21,5 GJ/t` | `> 21,5 GJ/t` *(Ineficiência Crítica)* |
| **Intensidade de Carbono (tCO₂/t)** | IABr / CBAM | `<= 1,45 tCO₂/t` *(CBAM OK)* | `1,46–1,85 tCO₂/t` | `> 1,85 tCO₂/t` *(Exposição Crítica)* |

---

## 3. KPIs Principais Analisados (Baseline)

| Indicador Executivo | Baseline Atual (500 Linhas) | Meta Global | Diagnóstico |
| :--- | :---: | :---: | :--- |
| **Rendimento Metálico Médio** | **89,4%** | `>= 92,0%` | **276 linhas** em Perda Crítica (`55,2%`) |
| **Intensidade Energética Média** | **20,7 GJ/t** | `<= 18,5 GJ/t` | **233 linhas** em Ineficiência Crítica |
| **Intensidade de Carbono Média** | **1,73 tCO₂/t** | `<= 1,45 tCO₂/t` | **249 linhas** em Exposição Crítica CBAM |
| **Cobertura L2 APC + Digital Twin** | **40,4%** *(202/500)* | `>= 85,0%` | 298 linhas em operação manual/legada |
| **Perda Evitável Anual Total** | **R$ 2.382,4M / ano** | Redução `>= 75%` | Metálico `R$ 946,0M` + Energia `R$ 763,0M` + CBAM/Qualidade `R$ 673,4M` |

---

## 4. Principais Insights Visuais Obtidos (Storytelling Q1–Q3)

### Q1 — Pareto de Perdas por Polo e Produto
- **Top 2 polos = `70,5%` (`R$ 1.679,9M/ano`):** **Vale do Aço (MG)** (`42,6%` | `R$ 1.014,2M`) + **Vale do Paraíba (RJ)** (`27,9%` | `R$ 665,7M`). Benchmark: **Pecém (CE)** com `90,7%` L2 APC, `94,2%` de rendimento e apenas `3,2%` das perdas (`R$ 75,2M`).
- **Top 2 produtos = `71,4%` (`R$ 1.700,1M/ano`):** **Bobinas Laminadas a Quente (BQ)** (`38,5%`) + **Placas de Aço Carbono (Slabs)** (`32,9%`).

![Pareto de Perdas por Polo Siderúrgico](outputs_steelcast/steelcast_q1_pareto_polos.png)

### Q2 — Gap Causal L2 APC + Digital Twin vs. Legado
- **L2 APC + Digital Twin (`202` linhas):** rendimento de **95,0%**, energia de **16,9 GJ/t**, carbono de **1,27 tCO₂/t** e perda média de **R$ 555,9k/linha**.
- **Operação Manual / Legado (`298` linhas):** rendimento de **85,6%**, energia de **23,2 GJ/t**, carbono de **2,05 tCO₂/t** e perda média de **R$ 7,62M/linha** (**`13,7x` maior**).

Explorar matriz causal interativa (Plotly Dark + CDN): [steelcast_q2_matriz_causal_interativa.html](outputs_steelcast/steelcast_q2_matriz_causal_interativa.html)

### Q3 — Plano Aciaria 4.0 (CAPEX `R$ 160,0M` em `298` linhas legadas)
- **3 Alavancas Integradas:** L2 APC + Digital Twin (`R$ 68M`) + Recuperação Térmica ISO 50001 (`R$ 52M`) + Carga Metálica & Descarbonização CBAM (`R$ 40M`).
- **Resultados Projetados:** rendimento **`93,9%`** *(Meta OK >= 92,0%)* · energia **`17,4 GJ/t`** *(Meta OK <= 18,5)* · carbono **`1,34 tCO₂/t`** *(Meta OK <= 1,45)* · linhas críticas **`276 -> 0`**.
- **Retorno Ano 1:** economia bruta **`R$ 1.783,6M/ano`** · ganho líquido **`R$ 1.623,6M`** · **ROI líquido `10,15x`** · **Payback `1,1 mês`**.

---

## 5. Como Executar Localmente

```bash
git clone https://github.com/wendellbarbosacosta-cmyk/steelcast-steelmaking-metallurgy-projeto.git
cd steelcast-steelmaking-metallurgy-projeto

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -v
python pipeline_steel_metallurgy_analytics.py
```

**Artefatos gerados em `outputs_steelcast/`:**
- `steelcast_q1_pareto_polos.png` (Seaborn 300 DPI — Q1)
- `steelcast_q2_matriz_causal_interativa.html` (Plotly Dark interativo via CDN — Q2)

**Base calibrada preservada na raiz:**
- `dataset_siderurgia_aciaria_steelcast.csv` (500 linhas, 17 colunas, 0 nulos — nunca sobrescrita pelo pipeline)

---

## 6. Próximos Passos (Fase 2 do Projeto)

1. Integração em tempo real OPC-UA / OSIsoft PI System para alertas térmicos sub-segundo em fornos BOF/EAF e lingotamento.
2. Modelo preditivo (XGBoost/LightGBM) de vida útil de refratários e risco de breakout no molde de lingotamento contínuo.
3. Otimização linear (MILP) de carga metálica (gusa, sucata, HBI/DRI e ferroligas) minimizando custo e pegada CBAM.
4. Passaporte digital de Aço Verde (Escopo 1+2) por bobina/placa para conformidade aduaneira europeia (CBAM).

---

## Auditoria e Certificação Técnica

Auditoria técnica concluída em **26/12/2026** com as seguintes validações e melhorias aplicadas:
- **Alinhamento de schema e preservação do CSV:** implementada `load_or_generate_dataset()` validando as 17 colunas canônicas (`dataset_siderurgia_aciaria_steelcast.csv`, 500 linhas, 0 nulos, erro máximo `0.0` na soma financeira), eliminando a duplicação do CSV dentro de `outputs_steelcast/`.
- **Derivação dinâmica de `control_regime` e parser seguro (`parse_bool_flag`):** corrige crash ao carregar diretamente o CSV calibrado (onde `control_regime` não existe) e garante compatibilidade com flags `bool`, `0/1` e `"Sim"`/`"Nao"` (`StringDtype`-safe no Pandas 3 / Python 3.14).
- **Vetorização completa e implementação de Q1/Q2/Q3:** removido o loop aninhado de `build_steel_dataset()` e adicionados `compute_executive_kpis()`, `responder_pergunta_1()`, `responder_pergunta_2()` e `simulate_aciaria_4_0()` (100% vetorizados em NumPy/Pandas).
- **Robustez visual e CLI:** backend headless `matplotlib.use("Agg")`, proteção UTF-8 no `stdout`, gráfico Pareto em 300 DPI sem sobreposições e Plotly Dark leve via `include_plotlyjs="cdn"`.
- **Qualidade automatizada:** suíte com **10 testes unitários Pytest (10/10 aprovados)** integrada ao **GitHub Actions CI**.

---

## Autor

**Wendell Barbosa Costa**  
Data Analyst  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)
