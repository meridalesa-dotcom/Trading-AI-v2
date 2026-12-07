# Trading AI v2

A Python paper-trading simulator that uses a PPO reinforcement learning agent to simulate BTC/USDT and ETH/USDT trades on 15-minute candles. It tracks virtual positions, trading fees and drawdown. All orders are simulated.

## Run locally

Use Python 3.10 or later. From the project directory, run the following commands in a Python environment.

~~~shell
python -m pip install -r requirements_trading_v2.txt
python trading_ai_v2.py --self-test
~~~

To process at most one new candle, run the following command with internet access.

~~~shell
python trading_ai_v2.py --once
~~~

Running without arguments starts the scheduled simulation. The simulator stores model weights, market history and virtual portfolio state locally in `ai_storage/`.
