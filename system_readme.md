# 🛡️ Project Aegis: Agentic Multimodal Financial Intelligence

**A hierarchical SOTA system for predictive alpha and risk-managed execution.**

---

## 📌 Project overview

Project Aegis is a sophisticated automated trading framework that moves beyond simple price forecasting. It utilizes an **iTransformer** for multivariate time-series prediction, a **Hidden Markov Model (HMM)** for market regime detection, and an **Agentic LLM layer** for final decision synthesis and execution. Together, these layers form a pipeline where statistical models produce structured signals and an agent reasons over them before any order is sent to a broker or paper-trading API.

---

## 💻 Hardware allocation strategy

To maximize efficiency and bypass local hardware bottlenecks, the project follows a **split-execution model**.

**Training engine — Kaggle (free tier).**  
The training workload runs on Kaggle’s infrastructure, leveraging the **16GB NVIDIA T4 GPU** and approximately **29GB of system RAM** to handle high-dimensional transformer training, large batches, and longer training runs that would be painful or impossible to sustain comfortably on an 8GB unified-memory laptop.

**Inference and execution — MacBook M2 (8GB RAM / 512GB SSD).**  
After the model is trained and exported, inference and orchestration happen locally on Apple Silicon. The M2 uses **MPS (Metal Performance Shaders)** and the **Neural Engine** where applicable for low-latency real-time inference and API orchestration—so the heavy lifting stays in the cloud while the MacBook focuses on fast decisions, risk checks, and connectivity.

---

## 🏗️ System components

### 1. The alpha engine (iTransformer)

Unlike standard Transformers that tokenize time steps, this module **tokenizes the entire history of individual variates**, which is better aligned with multivariate financial series where each feature (e.g. return, volume-derived feature, indicator) has its own trajectory over time.


- **Input:** Multivariate OHLCV data plus technical indicators such as **RSI** and **Bollinger Bands**.
- **Role:** Generates the **raw signal**—predicted returns for the forward horizon \(t+n\)—that downstream layers must interpret in context rather than trade blindly.

### 2. The context filter (Gaussian HMM)

A statistical layer that identifies the **hidden state** of the market—the regime the system believes it is in, even when price action is noisy.

- **States:** For example **bull (low volatility)**, **bear (high volatility)**, or **mean-reverting / chop**.
- **Role:** Acts as a **gatekeeper**. If the HMM detects a high-volatility regime, the system can automatically **increase the required confidence threshold** for the alpha engine so that forecasts are only acted on when the model and the environment agree that conditions justify exposure.

### 3. The agentic logic layer (ReAct agent)

This is the **brain** of the operation, powered by **Gemini 3 Pro** (or an equivalent multimodal / reasoning-capable model in the same role).

- **Function:** It receives structured reports from the **iTransformer** (forecast) and the **HMM** (regime). It performs a **reasoning** step to decide whether **macro sentiment**—for example from **news scraping** or similar feeds—**aligns** with the technical and statistical signals. The goal is not to replace the quant stack but to synthesize heterogeneous evidence into a single, auditable decision.
- **Output:** Executable **JSON commands**, for example: `{"action": "BUY", "size": "0.5%", "reasoning": "..."}`, which the execution layer can validate and route to paper or live infrastructure.

### 4. Risk and execution layer

- **Logic:** **Volatility-adjusted fractional Kelly** sizing so that position size scales with edge *and* with estimated risk, rather than using fixed notionals that ignore regime.
- **Safety:** **Hard-coded circuit breakers** that prevent trading if, for example, the **M2’s latency spikes** (suggesting overload or a broken path) or if **total daily drawdown** exceeds a **fixed percentage** defined in configuration. These are non-negotiable stops intended to cap tail behavior even when the model and agent both appear confident.

---

## 🚀 Execution plan

### Phase 1: Data engineering (local M2)

**Task:** Build a **robust data pipeline** using **yfinance** or **ccxt** (depending on whether the focus is equities, crypto, or both), including cleaning, alignment of bars, feature computation, and train/validation splits that respect time order.

**Output:** **Pre-processed `.parquet` files** optimized for fast loading on Kaggle—columnar storage, sensible dtypes, and minimal boilerplate when notebooks mount the dataset—so that training kernels spend time on the model, not on I/O and ad hoc parsing.

### Phase 2: High-compute training (Kaggle)

**Task:** Upload or version the **iTransformer architecture** into a **Kaggle kernel** (or equivalent notebook environment) and train with the T4 GPU.

**Optimization:** Use **weighted mean absolute error (WMAE)** as the loss function so that misses on **high-volume** or otherwise **high-impact** days are penalized more heavily than mistakes on thin, noisy sessions. That better matches the economic intuition that errors when liquidity and participation are high often matter more for P&L and risk.

**Deliverable:** An exported model artifact such as a **PyTorch `.pth`** checkpoint or an **`.onnx`** graph that can be consumed outside Kaggle for conversion and deployment.

### Phase 3: Model compression and local port (M2)

**Task:** Convert the Kaggle-trained model to **Core ML** or **ONNX** (and the surrounding preprocessing contract) so it can run efficiently on the MacBook M2’s **GPU and Neural Engine** where supported.

**Goal:** Enable end-to-end inference on the laptop with **under ~20 ms** typical latency from a prepared feature tensor to a prediction, subject to batch size and implementation details—fast enough that the agent and risk layer are not starved waiting on the alpha model.

**Verification:** Run a **local stress test** on **8GB unified memory** to ensure the stack does not push the machine into heavy **swap** use during sustained inference or small-batch streaming; if it does, batching, quantization, or graph simplification must be revisited before any capital is risked.

### Phase 4: Integration and paper trading (M2)

**Task:** Connect the **AI agent** to a **paper-trading API** (for example **Alpaca** or **Interactive Brokers** paper accounts) so that orders, fills, and slippage assumptions are exercised under realistic plumbing without real-money exposure.

**Monitoring:** Create a **local dashboard** using **Streamlit** on the M2 to visualize **iTransformer predictions** versus **HMM regimes** in (near) real time, alongside P&L and risk metrics so that debugging a bad day does not require spelunking through log files alone.

---

## 🛠️ Tech stack

| Layer | Technology |
|--------|------------|
| **Model architecture** | PyTorch, iTransformer, scikit-learn (HMM) |
| **Agent framework** | LangChain / agentic **ReAct** loop |
| **Inference hardware** | Apple Metal (**MPS**), Core ML |
| **Cloud compute** | Kaggle kernels (T4 GPU) |
| **Data handling** | Pandas; **Dask** where extra memory efficiency is needed on 8GB RAM |

---

## 📈 Performance metrics (CV and live paper trading)

To demonstrate professional discipline and comparability against baselines, this project tracks:

**Sharpe ratio.**  
Risk-adjusted return relative to volatility—useful for comparing strategies that might have similar raw return but different risk profiles.

**Maximum drawdown (MDD).**  
The worst **peak-to-trough** decline of the equity curve over the evaluation window—the “how bad did it get” number that stakeholders care about alongside average return.

**Inference latency.**  
Average time from **data arrival** (or bar close) to **execution command** on the M2, including preprocessing, model forward pass, agent call where applicable, and risk checks. This separates research-grade notebooks from systems that can actually keep up with the market.

**Regime accuracy.**  
The percentage of time (or events) where the **HMM** correctly identified **market shifts** early enough to be useful—for example, flagging elevated volatility before a trend break or chop-to-trend transition—evaluated with clear, pre-registered rules so the metric is not tortured post hoc.

---

*RTSM project — Project Aegis.*
