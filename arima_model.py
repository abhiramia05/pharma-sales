import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

def run_model():

    data = pd.read_csv('data/sales.csv', sep=';', engine='python')

    data = data[['Receipt Date', 'ReceteNetAmount']]

    data['Receipt Date'] = pd.to_datetime(
        data['Receipt Date'],
        errors='coerce',
        dayfirst=True
    )

    data['ReceteNetAmount'] = (
        data['ReceteNetAmount']
        .astype(str)
        .str.replace(' ', '', regex=False)
        .str.replace(',', '.', regex=False)
    )

    data['ReceteNetAmount'] = pd.to_numeric(data['ReceteNetAmount'], errors='coerce')

    data = data.dropna()

    sales_ts = data.groupby(data['Receipt Date'].dt.date)['ReceteNetAmount'].sum()

    sales_ts.index = pd.to_datetime(sales_ts.index)

    model = ARIMA(sales_ts, order=(5,1,0))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=30)

    future_dates = pd.date_range(
        start=sales_ts.index[-1] + pd.Timedelta(days=1),
        periods=30
    )

    # Save graph
    plt.figure(figsize=(10,5))
    plt.plot(sales_ts, label="Historical")
    plt.plot(future_dates, forecast, '--', label="Forecast")
    plt.legend()
    plt.title("Pharmaceutical Sales Forecast")
    plt.savefig("static/forecast.png")

    # Save forecast CSV
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Sales": forecast
    })

    forecast_df.to_csv("output/forecast.csv", index=False)

    return len(data)