import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

# Download stock data for PepsiCo and Coca-Cola
tickers = ['PEP', 'KO']
data = yf.download(tickers, start='2015-01-01', end='2023-01-01')['Close']

print(data.head())

# Perform cointegration test
score, p_value, _ = coint(data['PEP'], data['KO'] )
print(f'Cointegration test p_value: {p_value}')

# if p-value is low (<0.05), the pairs are cointegrated
if p_value < 0.05:
    print('The pairs are cointegrated.')
else:
    print('The pairs are not cointegrated.')


# Calculate the spread between the two stocks
data['Spread'] = data['PEP'] - data['KO']

# Plot the spread
plt.figure(figsize = (10,6))
plt.plot(data.index, data['Spread'], label = 'Spread (PEP - KO)')
plt.axhline(data['Spread'].mean(), color='red', linestyle='--', label = 'Mean')
plt.legend()
plt.title('Spread between PEP and KO')
plt.show()

# Define z-score to normalize the spread
data['Z-Score'] = (data['Spread'] - data['Spread'].mean()) / data['Spread'].std()

# Set thresholds for entering and exiting trades
upper_threshold = 2
lower_threshold = -2

# Initialize signals
data['Position'] = 0

# Generate signals for long and short positions
data['Position'] = np.where(data['Z-Score'] > upper_threshold, -1, data['Position']) # Short the spread
data['Position'] = np.where(data['Z-Score'] < lower_threshold, 1, data['Position']) # Long the spread
data['Position'] = np.where((data['Z-Score'] < 1) & (data['Z-Score'] > -1), 0, data['Position']) # Exit

# Plot Z_Score and positions
plt.figure(figsize = (10,6))
plt.plot(data.index, data['Z-Score'], label = 'Z-Score')
plt.axhline(upper_threshold, color='red', linestyle='--', label = 'Upper Threshold')
plt.axhline(lower_threshold, color='green', linestyle='--', label = 'Lower Threshold')
plt.legend()
plt.title('Z-Score of the Spread with Trade Signals')
plt.show()


# Calculate daily returns
data['PEP_Return'] = data['PEP'].pct_change()
data['KO_Return'] = data['KO'].pct_change()

# Strategy returns: long spread means buying PEP and shorting KO
data['Strategy_Returns'] = data['Position'].shift(1) * (data['PEP_Return'] - data['KO_Return'])

# Cumulative returns
data['Cumulative_Returns'] = (1 + data['Strategy_Returns']).cumprod()

# Plot cumulative returns
plt.figure(figsize = (10,6))
plt.plot(data.index, data['Cumulative_Returns'], label = 'Cumulative Return from Strategy')
plt.title('Cumulative Return of Pairs Trading Strategy')
plt.legend()
plt.show()


# Calculate Sharpe Ratio
sharpe_ratio = (data['Strategy_Returns'].mean() / data['Strategy_Returns'].std()) * np.sqrt(252)
print(f'Sharpe Ratio: {sharpe_ratio}')

# Calculate max drawdown
cumulative_max = data['Cumulative_Returns'].cummax()
drawdown = (cumulative_max - data['Cumulative_Returns']) / cumulative_max
max_drawdown = drawdown.max()
print(f'Max Drawdown: {max_drawdown}')
