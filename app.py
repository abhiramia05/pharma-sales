from flask import Flask, render_template, send_file
from model.arima_model import run_model

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    total_records = run_model()

    return render_template(
        "index.html",
        forecast=True,
        total_records=total_records
    )

@app.route('/download')
def download():
    return send_file("output/forecast.csv", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)