# Tourism Demand Forecasting with LSTM and Time-Series Models

## Overview

This project develops and compares multiple time-series forecasting approaches for monthly tourism demand.

The main objective is to evaluate whether deep learning models, particularly Long Short-Term Memory (LSTM) networks, can capture temporal patterns in tourism demand more effectively than traditional statistical and machine learning approaches.

The project benchmarks five models:

- ARIMA
- SARIMA
- XGBoost
- LSTM
- LSTM with Attention

Monthly tourism data is transformed into supervised learning sequences using a 12-month lookback window. Models are evaluated using chronological train, validation, and test splits to preserve temporal ordering and prevent look-ahead bias.

The final results show that the standard LSTM provides the strongest overall forecasting performance, achieving the lowest validation and test RMSE among the evaluated models.


## Project Workflow

The forecasting pipeline follows the structure:

1. Load and clean monthly tourism data
2. Construct time-series features
3. Generate 12-month sliding-window sequences
4. Split data chronologically into training, validation, and test sets
5. Scale features using training data only
6. Train statistical, machine learning, and deep learning models
7. Evaluate models using MAE, RMSE, and MAPE
8. Compare out-of-sample forecasting performance
9. Generate future forecasts using the selected LSTM model


## Data Preparation

The dataset contains monthly tourism visitor counts, including total visitors and visitor counts from several major origin countries.

The primary prediction target is:

`total_visitors`

The supervised learning models use the following features:

- Total visitors
- Korea visitors
- China visitors
- USA visitors
- Australia visitors
- Canada visitors

A 12-month lookback window is used to predict the following month's total visitor count.

Conceptually:

`Previous 12 months of features → Next month's total visitors`

For the LSTM models, the resulting input has the structure:

`(samples, sequence_length, features)`

where:

- `sequence_length = 12`
- `features = 6`


## Train / Validation / Test Design

Because this is a time-series forecasting problem, the dataset is split chronologically rather than randomly.

- **Training set:** model parameter estimation
- **Validation set:** model comparison and checkpoint selection
- **Test set:** final out-of-sample evaluation

No random shuffling is used.

For supervised learning models, feature scalers are fitted using the training period only and then applied to validation and test data. This prevents future information from entering the training process.


## Models

### ARIMA

ARIMA provides a classical univariate time-series baseline based on autoregressive terms, differencing, and moving-average components.

Configured order:

`ARIMA(2,1,2)`


### SARIMA

SARIMA extends ARIMA by explicitly modeling seasonal behavior.

Configured seasonal structure:

`SARIMA(1,1,1)(1,1,1,12)`

The seasonal period of 12 is designed to capture annual seasonality in monthly tourism demand.


### XGBoost

The 12-month historical sequence is flattened into a tabular feature vector before being passed to XGBoost.

For six features and a 12-month lookback:

`12 × 6 = 72 input features`

This provides a nonlinear machine-learning benchmark without explicitly modeling the sequential structure of the input.


### LSTM

The LSTM model directly processes the three-dimensional sequence:

`(batch_size, 12 months, 6 features)`

Architecture:

- 6 input features
- 64 hidden units
- 2 LSTM layers
- 20% dropout
- Linear output layer
- Adam optimizer
- Mean Squared Error loss

The model uses the final LSTM hidden representation to predict the next month's total visitor count.

During training, validation loss is monitored after each epoch and the model checkpoint with the lowest validation loss is retained for final evaluation.


### LSTM with Attention

The attention model extends the LSTM by assigning different weights to the hidden representations of different historical months.

Instead of relying only on the final LSTM output, the model computes a weighted combination of all historical time steps before producing the final forecast.

This allows the network to place different levels of emphasis on different periods within the 12-month historical window.


## Model Evaluation

Models are evaluated using:

- **MAE (Mean Absolute Error)** — average absolute forecasting error
- **RMSE (Root Mean Squared Error)** — gives greater penalty to large forecasting errors
- **MAPE (Mean Absolute Percentage Error)** — measures percentage forecasting error

Because the dataset includes the COVID-19 pandemic period, monthly visitor counts occasionally dropped close to zero. This causes percentage errors to become extremely large and makes MAPE unstable.

Therefore, **RMSE and MAE are used as the primary model comparison metrics**, while MAPE is treated with caution.


## Results

### Validation Performance

| Rank | Model | Validation RMSE |
|---|---|---:|
| 1 | LSTM | 169,041 |
| 2 | SARIMA | 174,916 |
| 3 | LSTM + Attention | 189,709 |
| 4 | ARIMA | 598,964 |
| 5 | XGBoost | 623,472 |

The LSTM achieved the strongest validation performance, narrowly outperforming SARIMA.


### Test Performance

| Rank | Model | Test RMSE |
|---|---|---:|
| 1 | LSTM | 721,080 |
| 2 | XGBoost | 1,132,073 |
| 3 | LSTM + Attention | 1,201,456 |
| 4 | ARIMA | 1,865,094 |
| 5 | SARIMA | 2,207,829 |

The standard LSTM achieved the lowest test RMSE and demonstrated the strongest overall out-of-sample performance.


### LSTM Performance

**Validation**

- MAE: ~128,971
- RMSE: ~169,041
- MAPE: ~5.37%

**Test**

- MAE: ~445,413
- RMSE: ~721,080
- MAPE: highly distorted by near-zero pandemic observations


## Key Findings

The standard LSTM produced the best overall forecasting results.

Several observations stand out:

1. **LSTM achieved the lowest validation and test RMSE**, supporting its selection as the final forecasting model.

2. **SARIMA performed very well during validation but deteriorated substantially during the test period.** This suggests that historical seasonal relationships became less reliable under structural changes in tourism demand.

3. **XGBoost generalized better to the test period than its validation performance might suggest**, but still underperformed the LSTM.

4. **Adding attention did not improve performance.** The additional model complexity was not beneficial for this relatively small monthly time-series dataset.

5. **MAPE became unreliable during the pandemic period** because visitor counts approached zero. RMSE and MAE therefore provide more meaningful comparisons for this dataset.

Overall, the results suggest that the LSTM was better able to capture nonlinear temporal relationships while maintaining stronger out-of-sample performance than the alternative models tested.


## Future Forecasting

After model comparison, the standard LSTM is selected for future forecasting.

A recursive forecasting extension generates future monthly predictions by rolling the 12-month input window forward and feeding predicted total visitor counts back into subsequent forecasting windows.

This extension is intended primarily as a demonstration of multi-step forecasting. Because future country-level visitor features are unknown, they are held at their latest observed values.

As a result, historical out-of-sample test performance remains the primary measure of model forecasting quality.


## Limitations and Potential Improvements

Several extensions could improve the forecasting framework:

- Perform systematic hyperparameter optimization for all models
- Use rolling or expanding-window cross-validation
- Explore direct multi-step forecasting instead of recursive forecasting
- Model future exogenous variables separately
- Introduce additional macroeconomic and tourism-related features
- Investigate structural-break or regime-aware forecasting methods
- Evaluate additional architectures such as GRU or Transformer-based models
- Improve treatment of pandemic-era observations and other extreme structural shocks

The current attention architecture is a simple temporal attention mechanism over LSTM outputs rather than a Transformer-style self-attention model.


## Project Structure

```text
src/
├── config.py
├── data_loader.py
├── feature_engineering.py
├── arima_model.py
├── xgboost_model.py
├── lstm_model.py
├── attention_model.py
├── evaluate.py
├── future_forecast.py
├── main.py
└── __init__.py