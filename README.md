# Stock Price Prediction using Numerical and Textual Analysis

## Overview

This project tries to predict the next day's closing value of the **BSE SENSEX** index. It works in two stages. First, it predicts from the index's own price history. Then it checks whether adding the sentiment of the previous day's news headlines improves the prediction.

Every model is compared against a naive baseline that simply says tomorrow's close equals today's close. A model is only useful if it beats that.

## Data

- **Stock prices:** daily SENSEX (`^BSESN`) Open, High, Low, Close and Volume from January 2021 to September 2023, downloaded with `yfinance`.
- **News headlines:** `Dataset/india-news-headlines.csv`, about 3.65 million Indian news headlines from January 2001 to March 2022 (columns `publish_date`, `headline_category`, `headline_text`). The file is about 265 MB and is stored with Git LFS.

## Dependencies

- Python 3
- `numpy`, `pandas`
- `matplotlib`, `seaborn`
- `scikit-learn`, `xgboost`
- `statsmodels`
- `yfinance`
- `nltk`, `textblob`

NLTK also needs these corpora:

```python
import nltk
nltk.download(['stopwords', 'wordnet', 'vader_lexicon'])
```

## Usage

1. Install [Git LFS](https://git-lfs.com/), then clone the repository so the dataset downloads in full:
   ```
   git lfs install
   git clone https://github.com/Karthisuresh19/Stock-Price-Prediction.git
   ```
2. Install the dependencies listed above.
3. Open `Stock_Price_Prediction_Using_Numerical_Textual_Analysis.ipynb` in Jupyter and run all cells.

## Approach

1. **Regression on previous-day prices.** The features are the previous day's Open, High, Low, Close and Volume, and the target is today's Close. The models are Linear Regression and Random Forest, with a chronological 75/25 train/test split.
2. **Time series (ARIMA).** First-order differencing makes the series stationary (checked with the Dickey-Fuller test), and ACF/PACF plots guide the choice of a SARIMAX(7,1,0) model. It is evaluated two ways:
   - one-step-ahead forecasts, where each test day is predicted from real prices up to the day before
   - a multi-step forecast of the whole test period at once
3. **Hybrid: prices plus news sentiment.** Headlines are grouped by day, cleaned (stop words removed, words lemmatized) and scored with NLTK's VADER sentiment analyzer. The previous day's compound sentiment score is added to the previous-day price features. The hybrid data is used to train these models:
   - Linear Regression
   - Random Forest
   - Decision Tree
   - AdaBoost
   - XGBoost

   To isolate the effect of the news, Linear Regression is also fit on the same rows without the sentiment feature.

## Results

Test-set RMSE (lower is better), in index points:

| Experiment | Model | Test RMSE | Naive baseline |
|---|---|---|---|
| Prices only (2023 test period) | Linear Regression | 384.7 | 375.8 |
| | Random Forest | 1,634.8 | |
| ARIMA (2023 test period) | One-step-ahead | 343.2 | 342.3 |
| | Multi-step | 2,680.4 | |
| Hybrid (Jan–Mar 2022 test period) | Linear Regression with news | 738.7 | 735.8 |
| | Linear Regression without news | 739.0 | |
| | Random Forest | 825.3 | |
| | AdaBoost | 847.1 | |
| | Decision Tree | 878.1 | |
| | XGBoost | 900.2 | |

## Findings

- **Daily SENSEX closes behave close to a random walk.** Linear Regression reaches R² 0.98 on the test set, but carrying today's close forward is just as accurate. The high R² comes from the index moving very little from one day to the next, not from real predictive skill.
- **Tree-based models do worse.** Random Forest, XGBoost, AdaBoost and Decision Tree cannot predict values above the highest price they saw in training, and prices kept rising through 2023.
- **ARIMA works only one day ahead.** One-step ARIMA matches the naive baseline. Multi-step forecasts flatten out within a few days, because past daily changes carry almost no information about future ones.
- **News sentiment made no measurable difference.** The RMSE was 738.7 with news and 739.0 without. The likely reason is that very few headlines in the dataset are about the market; most cover politics, cities and entertainment.
- **The hybrid results are not directly comparable to the others.** The news data ends in March 2022, so the hybrid models are tested on January to March 2022. That was a more volatile period than the 2023 test sets used in the first two experiments.

## Possible next steps

- Use market-specific news (business or finance headlines, or ones that name SENSEX companies) instead of all headlines.
- Predict daily returns or price direction instead of the price level, which removes the random-walk effect that inflates R².
- Get headline data that covers the same period as the price data, so all experiments share one test period.

## Author

Karthikeyan S
