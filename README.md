# Six-Hour Air Temperature Forecasting with an LSTM

## 1. Introduction

This project uses a long short-term memory (LSTM) network to forecast air temperature at a weather station in Jena, Germany. An LSTM is a type of recurrent neural network that updates a memory state as it reads a sequence. Here it reads hourly weather observations in chronological order, allowing the model to use patterns such as a steady temperature drop or a daily heating cycle.

## 2. Case Description

The task is single-station, single-target regression. At each forecast time, the model receives the most recent 24 hourly observations of temperature, pressure, and relative humidity. It estimates the temperature exactly six hours after the last observation. For example, an input window ending at 12:00 produces a forecast for 18:00.

The comparison model is **persistence**. It forecasts the last observed temperature at the six-hour target time. Comparing both models on identical windows measures whether the LSTM improves on that simple forecast.

## 3. Data Description

The Jena Climate 2009–2016 dataset comes from the Max Planck Institute for Biogeochemistry and contains 420,551 ten-minute records. The notebook keeps observations at the top of each hour and rebuilds a regular hourly index. This yields 70,128 hourly slots from 2009-01-01 01:00 to 2017-01-01 00:00, with 91 missing values in each selected feature. [TensorFlow dataset overview](https://www.tensorflow.org/tutorials/structured_data/time_series#the_weather_dataset) · [Source data ZIP](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip)

| CSV column | Unit | Role |
| --- | --- | --- |
| `Date Time` | Timestamp | Orders observations and determines forecast times |
| `T (degC)` | °C | Historical input and future prediction target |
| `p (mbar)` | mbar | Historical input |
| `rh (%)` | % | Historical input |

The notebook splits the hourly series chronologically. It standardizes all three features using the training period’s mean and standard deviation. Each window and its target must fall within one split. Windows with a missing input value or target are dropped.

| Split | Share of hourly slots | Hourly slots | Valid windows |
| --- | ---: | ---: | ---: |
| Training | 70% | 49,089 | 49,010 |
| Validation | 15% | 10,519 | 10,446 |
| Test | 15% | 10,520 | 10,388 |

## 4. Performance Analysis

Both models are scored in degrees Celsius on 10,388 held-out forecasts with target times from 2015-10-21 22:00 to 2017-01-01 00:00. Mean absolute error (MAE) measures the average size of the forecast error. Root mean squared error (RMSE) gives large errors more weight. Lower values are better for both metrics.

| Model | Test MAE (°C) | Test RMSE (°C) |
| --- | ---: | ---: |
| LSTM | **1.591** | **2.064** |
| Persistence | 3.033 | 4.035 |

The LSTM reduced MAE by **1.442 °C (47.6%)** and RMSE by **48.8%** relative to persistence. Validation MSE on the standardized scale fell from 0.0977 in the first epoch to 0.0651 in epoch 12, the best epoch of the run. The run used TensorFlow 2.21.0 and Keras 3.14.1 on CPU.

The test uses rolling forecast times, so every prediction can use the observations available at its own forecast time. The results apply to a six-hour lead time at the Jena station and reflect the test windows with complete inputs and targets.

## 5. Coding

The [LSTM Temperature Forecasting notebook](LSTM%20Temperature%20Forecasting.ipynb) contains the full implementation. It downloads and cleans the CSV, builds arrays of shape `(samples, 24, 3)`, trains the model, and compares the forecasts with persistence after converting both back to Celsius.

~~~python
model = tf.keras.Sequential([
    tf.keras.Input(shape=(lookback, len(features))),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")
~~~

The model has 4,641 trainable parameters. It trains for up to 12 epochs with a batch size of 128 and random seed 42. Early stopping monitors validation mean squared error, allows three epochs without improvement, and restores the best weights. The evaluation cell prints the error table and plots observations and both forecasts for the first test week.

### Run the notebook

Use Python 3.12 and install the notebook dependencies.

~~~bash
python -m pip install tensorflow-cpu==2.21.0 keras==3.14.1 numpy==2.4.4 pandas==3.0.3 matplotlib==3.10.8 jupyterlab
jupyter lab "LSTM Temperature Forecasting.ipynb"
~~~

Select the Python kernel for that environment and run all cells in order. The first code cell downloads the dataset.
