# Previsão de Séries Temporais Financeiras (Jane Street)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Google Colab](https://img.shields.io/badge/Ambiente-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Projeto acadêmico desenvolvido para a disciplina de **Redes Neurais (3ª Unidade)**, focado na modelagem e comparação de arquiteturas recorrentes (**GRU, LSTM, CNN–LSTM e LSTM com Mecanismo de Atenção**) aplicadas à previsão de retornos financeiros multivariados de alta frequência utilizando o dataset **Jane Street Real-Time Market Data Forecasting**.

Este documento organiza o projeto em:
- **Contexto, Arquitetura de Repositório e Ambiente**;
- **Core**: pipeline base comum a todas as arquiteturas;
- **Arquiteturas Avaliadas** e **Resultados**;
- **Trabalhos Futuros**, incluindo o protocolo de ablação e a análise de interpretabilidade (XAI) planejados.

---

## Sumário

1. [Introdução ao Problema e ao Dataset](#1-introdução-ao-problema-e-ao-dataset)
2. [Organização do Repositório](#2-organização-do-repositório)
3. [Tecnologias e Configuração do Ambiente](#3-tecnologias-e-configuração-do-ambiente)
4. [Core](#4-core)
5. [Arquiteturas Avaliadas](#5-arquiteturas-avaliadas)
6. [Resultados Obtidos e Visualizações](#6-resultados-obtidos-e-visualizações)
7. [Trabalhos Futuros](#7-trabalhos-futuros)
8. [Autores](#8-autores)
9. [Licença](#9-licença)
10. [Referências](#10-referências)

---

## 1. Introdução ao Problema e ao Dataset

A previsão de retornos em mercados financeiros de alta frequência é um desafio clássico de séries temporais multivariadas, caracterizado por baixa relação sinal-ruído, não estacionariedade e mudanças abruptas de regime (*regime shifts*). O objetivo deste projeto é desenvolver e comparar arquiteturas de redes neurais recorrentes (**GRU, LSTM, CNN–LSTM e LSTM com Mecanismo de Atenção**) capazes de capturar dependências temporais nesse cenário.

O conjunto de dados utilizado é baseado na competição **Jane Street Real-Time Market Data Forecasting** (via espelho público no Kaggle), composto por:

- **Estrutura temporal:** Registros indexados por dia de negociação (`date_id`), instante intradiário (`time_id`) e ativo (`symbol_id`).
- **Variáveis de entrada (`features.csv` / `train.parquet`):** 79 *features* anonimizadas e derivadas de sinais de mercado (`feature_00` a `feature_78`), com presença frequente de valores ausentes (`NaN`).
- **Variáveis alvo e peso (`responders.csv` / `train.parquet`):** 9 respostas de mercado em diferentes horizontes (`responder_0` a `responder_8`), sendo `responder_6` o alvo principal, acompanhado da coluna `weight`, que define a relevância de cada amostra na avaliação.

---

## 2. Organização do Repositório

O projeto é estruturado para integração nativa com o **Google Colab**, evitando perda de artefatos entre sessões de GPU:

```text
Unidade3/
├── data/
│   ├── raw/
│   │   ├── train.parquet/            # Série temporal principal (10 partições: features, alvos e pesos)
│   │   ├── lags.parquet              # Defasagens auxiliares fornecidas na base
│   │   ├── features.csv              # Metadados e tags das 79 features
│   │   ├── responders.csv            # Metadados dos 9 alvos (responders)
│   │   └── Data info.txt             # Documentação descritiva original da base
│   └── processed/                    # Gerado pelo 02_preparacao_core.ipynb
│       ├── train.parquet             # Treino (70%) — padronizado, Top 40 features
│       ├── val.parquet               # Validação (15%)
│       ├── test.parquet              # Teste (15%)
│       ├── selected_features.json    # Lista das Top 40 features
│       └── feature_importance.csv    # Ranking completo das 79 features
├── graphs/                           # Figuras da EDA, curvas de aprendizado e predito vs. real
├── models/                           # Checkpoints (.keras), históricos de treino e scaler
├── 00_loader.ipynb                   # Download do dataset (kagglehub) para o Drive
├── 01_eda.ipynb                      # Análise exploratória e validação estatística
├── 02_preparacao_core.ipynb          # Split temporal, seleção de features e padronização
├── 03_core_lstm.ipynb                # Arquitetura LSTM (baseline)
├── 03_core_cnn_lstm.ipynb            # Arquitetura CNN–LSTM
├── 03_core_gru.ipynb                 # Arquitetura GRU
├── 03_core_lstm_attention.ipynb      # Arquitetura LSTM + Self-Attention
├── Apresentacao.pptx                 # Slides da apresentação
├── README.md                         # Documentação técnica do projeto
└── LICENSE                           # Licença MIT
```

---

## 3. Tecnologias e Configuração do Ambiente

### Stack Tecnológica
- **Linguagem:** Python 3.10+
- **Deep Learning:** TensorFlow 2.x / Keras (`GRU`, `LSTM`, `Conv1D`, `MultiHeadAttention`, `sample_weight`, `mixed_float16`)
- **Manipulação de Dados e Seleção de Atributos:** Pandas, NumPy, PyArrow, Scikit-Learn (`StandardScaler`, `RandomForestRegressor`)
- **Estatística e Visualização:** Statsmodels (teste ADF), Matplotlib, Seaborn
- **Infraestrutura:** Google Colab (GPU Tesla T4) conectado ao Google Drive

### Passo a Passo para Execução

1. **Sincronizar o repositório** na pasta `MyDrive/ProjetosRedesNeurais/Unidade3/` do Google Drive (ou criar um atalho para a pasta compartilhada nesse caminho).
2. **Ingestão dos dados (`00_loader.ipynb`):** baixa o espelho público do dataset para `data/raw/`.
3. **Análise exploratória (`01_eda.ipynb`):** gera as figuras `graphs/eda_*.png` que fundamentam as decisões do Core.
4. **Preparação (`02_preparacao_core.ipynb`):** gera `data/processed/` e `models/core_scaler.joblib`. Executado **uma única vez**; todos os modelos reutilizam esses arquivos.
5. **Modelos (`03_core_*.ipynb`):** com acelerador **GPU** ativado, execute cada notebook de arquitetura (um por vez). Cada um treina, avalia no teste e salva checkpoint, histórico e figuras.

> **Notas para o Colab gratuito (~12,7 GB de RAM):** os notebooks `03_core_gru.ipynb` e `03_core_lstm_attention.ipynb` carregam os *splits* coluna a coluna direto para arrays `float32` (sem cópia intermediária via DataFrame), mantendo o pico de RAM em ~5 GB. Eles também gravam os artefatos primeiro no disco local do Colab (`/content/saida`) e só no final copiam para o Drive, com verificação — gravar diretamente através de um atalho para a pasta de outra conta pode falhar silenciosamente.

---

## 4. Core

### Ingestão e Eficiência de Memória

- **Downcasting de Tipos:** conversão de `float64` para `float32`, reduzindo o uso de RAM no Colab.
- **Filtro de Período Estável (`date_id >= 700`):** a partir do dia 700 a estrutura diária se estabiliza em 968 `time_id`s (999 dias, 34,76M registros), reduzindo *domain shift* e tempo de treino.
- **Seleção de Features:** Top 40 via `RandomForestRegressor` ponderado por `weight`, ajustado **exclusivamente no treino**, para podar ruído e colinearidade antes das redes recorrentes.

### Pré-processamento

- **Padronização sem Vazamento:** `StandardScaler` ajustado (`partial_fit`) exclusivamente no treino e aplicado (`transform`) na validação e no teste.
- **Imputação Neutra (`NaN = 0`):** nulos preenchidos com `0.0` após a padronização (equivalente à média do treino).

### Estratégia de Validação

- **Proibição de Split Aleatório:** divisão estritamente cronológica por `date_id`, evitando *data leakage* do futuro (a EDA mostrou *volatility clustering* e *regime shifts*).
- **Partição 70% / 15% / 15%:**

| Conjunto | `date_id` | Dias | Registros | Uso |
| :--- | :---: | :---: | :---: | :--- |
| **Treino** | `700 – 1398` | 699 | 23,7M | Seleção de *features*, *scaler* e treinamento |
| **Validação** | `1399 – 1547` | 149 | 5,4M | *Early Stopping*, `ReduceLROnPlateau` e escolha da melhor época |
| **Teste** | `1548 – 1698` | 151 | 5,6M | Avaliação final única (*holdout* futuro, contendo pico de volatilidade `std ≈ 2,35`) |

### Sequenciamento

- Janelas 3D `(T = 128, F = 40)` com `stride = 16`, construídas **sem cruzar dias ou ativos** (fronteiras `(symbol_id, date_id)`), alvo no último passo da janela e filtro `weight > 0`.

### Treinamento, Pesos e Métricas

| Componente | Decisão | Observação |
| :--- | :--- | :--- |
| **Função de Perda** | `loss='mse'` + `sample_weight=weight` | Minimizar o MSE ponderado é equivalente a maximizar o Weighted $R^2$. |
| **Otimizador / Batch** | `Adam(lr=1e-3)` + `ReduceLROnPlateau(patience=2, factor=0.5)` | `batch_size = 4096`, precisão mista `mixed_float16` (saída em `float32`). |
| **Early Stopping** | `patience=5` monitorando **Weighted $R^2$** de validação | Restaura os pesos da melhor época. |
| **Métrica Principal** | **Zero-Mean Weighted $R^2$** | Calculada sobre o conjunto inteiro de validação/teste ao fim de cada época (**nunca** média simples por *batch*). |
| **Métricas Secundárias** | **RMSE** e **MAE** (ponderados) | Comparabilidade com a literatura. |

$$R^2_w = 1 - \frac{\sum_i w_i (y_i - \hat{y}_i)^2}{\sum_i w_i y_i^2}$$

- **Semente:** `SEED = 42` em todos os experimentos.
- **Persistência:** o melhor checkpoint de cada arquitetura é salvo em `models/core_<modelo>.keras`, com histórico em `models/core_<modelo>_history.csv`.

---

## 5. Arquiteturas Avaliadas

Todas as arquiteturas usam **exatamente o mesmo pipeline Core** (dados, *features*, janelas, semente e protocolo de treino); **apenas o modelo muda**.

| Modelo | Topologia | Parâmetros | Hipótese |
| :--- | :--- | :---: | :--- |
| **LSTM** (baseline) | `LSTM(64)` → `Dense(64, relu)` → `Dropout(0.2)` → `Dense(1)` | 31.105 | Referência recorrente com célula de memória. |
| **CNN–LSTM** | `Conv1D(64, k=3, causal)` → `MaxPool1D(2)` → `LSTM(64)` → `Dense(64)` → `Dropout(0.2)` → `Dense(1)` | 44.993 | Extração de padrões locais antes da recorrência. |
| **GRU** | `GRU(64)` → `Dense(64, relu)` → `Dropout(0.2)` → `Dense(1)` | 24.577 | `GRU ≥ LSTM` em dados ruidosos, com menos parâmetros. |
| **LSTM + Self-Attention** | `LSTM(64, return_sequences=True)` → `MultiHeadAttention(4×16)` com o **último passo como *query*** e a janela inteira como *key/value* → `Add(último passo + contexto)` + `LayerNorm` → `Dense(64)` → `Dropout(0.2)` → `Dense(1)` | 47.873 | Ponderar dinamicamente os passos mais informativos da janela. |

> **Nota metodológica:** a BiLSTM foi descartada para evitar *look-ahead bias* (vazamento bidirecional do futuro para o passado dentro da janela).
>
> **Histórico da LSTM + Attention:** uma primeira versão resumia a janela pela **média** dos 128 passos (`GlobalAveragePooling1D`) e praticamente não aprendeu (Val $R^2_w$ = `0.000971`, Teste = `0.000721`). Como o alvo corresponde ao último passo da janela, a média diluía a informação mais recente; usar o último passo como *query* e mantê-lo na conexão residual resolveu o problema.

---

## 6. Resultados Obtidos e Visualizações

### 6.1 Comparativo Geral das Arquiteturas

| Modelo | Weighted R² (Val) | Weighted R² (Teste) | RMSE (Val / Teste) | MAE (Val / Teste) | Parâmetros | Melhor época | Tempo (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM** (baseline) | `0.015193` | `0.002602` | `0.70711 / 0.73355` | `0.46267 / 0.48372` | 31.105 | 5 (stop em 10) | 13,26 |
| **CNN–LSTM** | `0.015846` | `0.002594` | `0.70687 / 0.73355` | `0.46202 / 0.48337` | 44.993 | 7 (stop em 12) | 15,86 |
| **GRU** | **`0.016168`** | `0.001887` | **`0.70676`** `/ 0.73381` | `0.46260 / 0.48403` | **24.577** | 7 (stop em 12) | 16,33 |
| **LSTM + Self-Attention** | `0.016013` | **`0.004074`** | `0.70681 /` **`0.73301`** | `0.46209 /` **`0.48316`** | 47.873 | 7 (stop em 12) | 16,67 |

**Principais achados:**

1. **Validação — empate técnico:** as quatro redes ficaram entre `+0.0152` e `+0.0162`. A **GRU** obteve o maior valor com o menor modelo (21% menos parâmetros que a LSTM), sustentando a hipótese `GRU ≥ LSTM` na validação.
2. **Teste — destaque da Atenção:** no período futuro, a **LSTM + Self-Attention** obteve `+0.004074` (≈ 1,6× a LSTM e 2,2× a GRU), com os menores RMSE e MAE, e a menor queda Validação → Teste (`−75%`, contra `−83%` da LSTM e `−88%` da GRU).
3. **Regime shift:** todas as arquiteturas mantiveram $R^2_w > 0$ no teste, mas com queda forte em relação à validação — o *concept drift* pesa mais que a escolha da célula recorrente.
4. **Referência da literatura:** modelos congelados do pódio da competição atingiram ~`0.01413` (e ~`0.01942` com *Online Learning*), patamar comparável aos valores de validação obtidos aqui.
5. **Cautela estatística:** cada arquitetura foi treinada com uma única semente; diferenças na quarta casa decimal devem ser confirmadas com múltiplas execuções (ver Trabalhos Futuros).

### 6.2 Figuras Geradas (`graphs/`)

- `eda_estabilidade_temporal.png`, `eda_alvo_e_pesos.png`, `eda_correlacao_responders.png`, `eda_valores_ausentes.png`, `eda_correlacao_features.png`, `eda_regime_shift.png` — evidências da EDA.
- `core_splits_temporais.png` — partição cronológica 70/15/15.
- `core_feature_importance_top40.png` — ranking das 40 *features* selecionadas (Random Forest ponderado).
- `core_<modelo>_learning_curves.png` — MSE ponderado de treino e Weighted $R^2$ de validação por época, para `lstm`, `cnn_lstm`, `gru` e `lstm_attention`.
- `core_<modelo>_pred_vs_real.png` — `responder_6` real vs. predito nas primeiras 300 janelas do teste.

---

## 7. Trabalhos Futuros

### 7.1 Estudos de Ablação (planejados, não executados nesta entrega)

O protocolo abaixo foi planejado para alterar **um fator por vez** sobre o Core e medir o impacto no *Weighted $R^2$*, mas não foi executado por limitação de tempo. Fica registrado como referência para a continuação do projeto:

| Bloco | Dimensão | Padrão (Core) | Alternativa planejada |
| :--- | :--- | :--- | :--- |
| **A** | Imputação de dados ausentes | `NaN = 0` após padronização | *Forward Fill* por `symbol_id` (ordenado por `date_id`/`time_id`), depois padronização e zero para nulos iniciais |
| **B** | Engenharia de *features* (incremental) | Top 40 originais (sem derivadas) | **B1** médias *cross-sectional* por `date_id`/`time_id` → **B2** estatísticas *rolling* por `symbol_id` → **B3** interações temporais (ex.: `feature_06 * time_id`) → **B4** agregados por linha (`mean`, `std`, `range`) |
| **C** | Estrutura da sequência | `T = 128` (`stride = 16`) | `T ∈ {64, 256}` e dia inteiro (`T = 968`) |
| **D** | Alvos auxiliares (*multi-task*) | Apenas `responder_6` | `responder_6` + `3` (`r = 0,75`) + `7` + `8` |
| **E** | Robustez da *loss* | `MSE` + `sample_weight` | `Huber` + `sample_weight` (caudas pesadas, curtose = 7,41) |

**Justificativa do Bloco B:** o 8º colocado da competição relatou **+0.002** com novas *features*; o `AKHIL-149` relatou **+29%** de R² sobre a baseline com interações e agregados. B1 (contexto transversal do mercado) e B2 (dinâmica temporal de cada ativo) são **complementares** — a solução de topo usou ambas.

### 7.2 Interpretabilidade da Atenção (XAI)

- Extrair os pesos da camada `MultiHeadAttention` do modelo **LSTM + Self-Attention** e analisar a distribuição média por posição dentro da janela (`T = 128`), identificando quais instantes mais influenciam a previsão de `responder_6`. Uma análise ao longo do pregão inteiro (968 `time_id`s) exigiria treinar a variante com `T = 968`.

### 7.3 Outras Direções

- **Múltiplas sementes:** repetir cada arquitetura com várias sementes e reportar média ± desvio, para confirmar se as diferenças observadas (sobretudo a vantagem da Atenção no teste) são consistentes.
- **Online Learning (Aprendizagem Contínua):** atualizar os pesos incrementalmente durante o teste (no pódio da competição, elevou o Weighted $R^2$ de `0.01413` congelado para `0.01942`, ganho de `+0.00529`).
- **Ensembling Híbrido:** combinar redes recorrentes (GRU / LSTM + Attention) com modelos tabulares (XGBoost / LightGBM).
- **Otimização Sistemática de Hiperparâmetros:** busca automatizada (Optuna/Hyperband) para `units`, `dropout`, `T`, `batch_size` e `lr`.
- **Transferibilidade:** testar o mesmo pipeline em outros datasets financeiros multivariados (ex.: *Limit Order Book*, *Optiver* ou cripto).

---

## 8. Autores

| Autor | Perfil |
| :--- | :--- |
| **Anderson Carlos da Silva Morais** | [GitHub](https://github.com/AndersonCSM) |
| **Pablo Geraldo Linhares do Nascimento Leite** | [GitHub](https://github.com/pablonascimento1) |

*Instituição: Universidade Federal Rural do Semi-Árido (UFERSA) — Engenharia de Computação.*

---

## 9. Licença

Este projeto está licenciado sob a **Licença MIT** — consulte o arquivo [`LICENSE`](./LICENSE) na raiz do repositório para obter mais detalhes.

---

## 10. Referências

- **Competição Original:** Jane Street Real-Time Market Data Forecasting (Kaggle). Disponível em: https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting
- **Espelho Público dos Dados:** Mohamed Sameh — *Jane Street Dataset* (Kaggle Datasets). Disponível em: https://www.kaggle.com/datasets/mohamedsameh0410/jane-street-dataset/data
- **Referências Técnicas da Competição:**
  - *Group 3 Time Series (Part 1)* — https://www.kaggle.com/code/hangyuzhou0604/group3-timeseries-part1
  - *XGBoost for R²* — https://www.kaggle.com/code/angerr/xgboost-for-r
  - *Immutables JSRMF* — https://www.kaggle.com/code/harshavardhankonisa/immutables-jsrmf
  - *Jane Street Time Series Analysis, EDA & Ensemble* — https://www.kaggle.com/code/marylumin/jane-street-time-series-analysis-eda-ensemble
