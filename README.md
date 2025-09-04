# Deep Reinforcement Learning for Stock Trading

**Author:** Amardip Banerjee  
**Institution:** Indian Institute of Technology, Kharagpur  
**Program:** Dual Degree (B.Tech + M.Tech), Manufacturing Science and Industrial Engineering (2021-2026)

---

## 1. Project Overview

This project implements a Deep Reinforcement Learning (DRL) agent to learn profitable stock trading strategies from historical market data. The agent's goal is to make optimal sequential decisions—buy, sell, or hold—to maximize its portfolio value over time.

The core of this project is a custom trading environment built with **`Gymnasium`** and a sophisticated **Recurrent Proximal Policy Optimization (Recurrent PPO)** agent from **`Stable-Baselines3 Contrib`**. This agent utilizes a Long Short-Term Memory (LSTM) network, making it particularly effective for analyzing time-series data like stock price movements.

Separate models were trained for five major technology stocks: **NVIDIA (NVDA), Apple (AAPL), Microsoft (MSFT), Google (GOOGL), and Amazon (AMZN)**. The performance of each trained agent was then evaluated on an unseen test dataset from early 2022 to mid-2024 and benchmarked against a traditional "Buy and Hold" strategy.

---

## 2. Methodology

### 2.1. Reinforcement Learning Framework

The problem is modeled as a Reinforcement Learning task with the following components:

- **Agent**: The Recurrent PPO model that learns the trading strategy.
- **Environment**: A custom `StockTradingEnv` that simulates the stock market based on historical data.
- **State (Observation)**: The information the agent receives at each step. This includes a window of the last **30 days** of market data (Open, High, Low, Close, Volume) along with the agent's current portfolio status (normalized balance and shares held).
- **Action**: The decision the agent can make: `Hold (0)`, `Buy (1)`, or `Sell (2)`.
- **Reward**: The feedback signal for each action. The reward is calculated as the **logarithmic return of the portfolio's net worth**, which encourages stable, compounded growth. The formula is:
  $$R_t = \log\left(\frac{\text{NetWorth}_{t+1}}{\text{NetWorth}_t}\right)$$

### 2.2. The Agent: Recurrent PPO

A **Recurrent PPO** agent with an **`MlpLstmPolicy`** was chosen for this task.

- **PPO** is a state-of-the-art, model-free algorithm known for its stability and reliable performance.
- The **recurrent (LSTM)** component provides the agent with "memory," allowing it to recognize temporal patterns and dependencies in the historical price data, which is crucial for making informed trading decisions.

### 2.3. Data and Preprocessing

- **Data Source**: Historical daily stock data was fetched using the `yfinance` library.
- **Tickers**: NVDA, AAPL, MSFT, GOOGL, AMZN.
- **Training Period**: `2009-01-01` to `2022-01-01`.
- **Testing Period**: `2022-01-02` to `2024-06-01`.
- **Preprocessing**: The OHLCV (Open, High, Low, Close, Volume) features were normalized using `MinMaxScaler` to scale them between 0 and 1. This standardization step is essential for the effective training of the neural network.

---

## 3. Technology Stack

- **Python 3.12**
- **Reinforcement Learning**: `Gymnasium`, `Stable-Baselines3`, `sb3_contrib`
- **Data Handling**: `Pandas`, `NumPy`
- **Data Fetching**: `yfinance`
- **Data Visualization**: `Matplotlib`
- **Machine Learning**: `scikit-learn`

---

## 4. Setup and Usage

1.  **Create a Conda Environment:**

    ```bash
    conda create -n rl_env python=3.12
    conda activate rl_env
    ```

2.  **Install Dependencies:** Create a `requirements.txt` file with the following content and run the pip install command.

    **`requirements.txt`:**

    ```
    pandas
    numpy
    yfinance
    matplotlib
    scikit-learn
    gymnasium
    stable-baselines3[extra]
    sb3_contrib
    tqdm
    ipywidgets
    ```

    **Installation Command:**

    ```bash
    pip install -r requirements.txt
    ```

    _Note: `stable-baselines3[extra]` installs PyTorch and other useful dependencies for the agent._

3.  **Run the Notebook:** Launch Jupyter and run the cells in the `DRL_stock_trading.ipynb` notebook to train the models and visualize the evaluation results.

    ```bash
    jupyter notebook
    ```

---

## 5. Results and Analysis

The agent was trained for 50,000 timesteps on each stock's training data. Its performance was then evaluated on the test data from January 2022 to June 2024 with an initial balance of **$10,000**.

### Performance Summary

The table below shows the final net worth and percentage return for both the RL Agent and a simple Buy & Hold strategy.

| Stock Ticker | RL Agent Final Worth | RL Agent Return (%) | Buy & Hold Final Worth | Buy & Hold Return (%) |
| :----------- | :------------------- | :------------------ | :--------------------- | :-------------------- |
| **NVDA**     | $41,427.92           | **314.28%**         | $36,449.45             | 264.49%               |
| **AAPL**     | $10,000.00           | 0.00%               | $10,711.43             | **7.11%**             |
| **MSFT**     | $14,080.73           | **40.81%**          | $12,674.56             | 26.75%                |
| **GOOGL**    | $12,689.48           | **26.89%**          | $11,897.25             | 18.97%                |
| **AMZN**     | $11,294.55           | **12.95%**          | $10,354.19             | 3.54%                 |

_(All results are sourced from the notebook output)_.

### Visualizations

**NVIDIA (NVDA) Performance**
![NVDA Performance](output/NVDA.png)
**Analysis**: The agent demonstrates strong performance on NVDA, outperforming the Buy-and-Hold benchmark with a final return of **314.28%**. It successfully capitalized on the stock's significant upward trend during the test period.

**Apple (AAPL) Performance**
![AAPL Performance](output/AAPL.png)
**Analysis**: For AAPL, the agent implemented a highly conservative strategy, resulting in a **0.00% return**. It effectively preserved capital but failed to identify profitable opportunities, thus underperforming the 7.11% return from a Buy-and-Hold strategy.

**Microsoft (MSFT) Performance**
![MSFT Performance](output/MSFT.png)
**Analysis**: The agent's performance on MSFT was successful, generating a **40.81% return** and outperforming the Buy-and-Hold benchmark of 26.75%.

**Google (GOOGL) Performance**
![GOOGL Performance](output/GOOGL.png)
**Analysis**: The agent achieved a profitable return of **26.89%** for GOOGL, which was superior to the 18.97% return from buying and holding.

**Amazon (AMZN) Performance**
![AMZN Performance](output/AMZN.png)
**Analysis**: The agent for AMZN also showed strong results, achieving a **12.95% return** and comfortably beating the benchmark's 3.54% return.

---

## 6. Conclusion and Future Work

This project successfully demonstrates that a Recurrent PPO agent can learn complex, profitable strategies for trading individual stocks. The agent's ability to outperform a simple Buy-and-Hold strategy in 4 out of 5 tested stocks highlights the potential of DRL in algorithmic trading.

**Potential future improvements could include:**

- **Multi-Stock Environment**: Training a single agent that can trade a portfolio of multiple stocks simultaneously to learn diversification strategies.
- **Expanded Feature Set**: Incorporating technical indicators (e.g., RSI, MACD) or market sentiment data into the observation space.
- **Algorithm Tuning**: Experimenting with different DRL algorithms (like A2C or SAC) and optimizing the hyperparameters of the PPO model.
- **Transaction Costs**: Adding a penalty for transactions (e.g., a small percentage of the trade value) to simulate more realistic trading conditions.
