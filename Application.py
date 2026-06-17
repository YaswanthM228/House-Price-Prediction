from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("final_model.pkl", "rb"))

# Load columns
model_columns = pickle.load(open("columns.pkl", "rb"))


# ===================== HOME PAGE =====================
@app.route('/')
def home():
    return render_template('home.html')


# ===================== PREDICTION PAGE =====================
@app.route('/predict_page')
def predict_page():
    return render_template('index.html')


# ===================== PREDICTION =====================
@app.route('/predict', methods=['POST'])
def predict():
    try:

        # Get form data
        area = float(request.form['area'])
        bedrooms = float(request.form['bedrooms'])
        bathrooms = float(request.form['bathrooms'])
        floors = float(request.form['floors'])
        house_age = float(request.form['house_age'])

        # Create dataframe
        input_df = pd.DataFrame([{
            'sqft_living': area,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'floors': floors,
            'house_age': house_age
        }])

        # Add missing columns
        for col in model_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Match column order
        input_df = input_df[model_columns]

        # Prediction
        prediction = model.predict(input_df)

        # Reverse log transformation
        price = np.expm1(prediction)

        return render_template(
            'result.html',
            prediction_text=f"₹ {int(price[0]):,}"
        )

    except Exception as e:

        return render_template(
            'result.html',
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)