from flask import Flask, request, render_template
import numpy as np
import pickle
import os

# --- Load model and scalers ---
model = pickle.load(open('model/model.pkl', 'rb'))
sc = pickle.load(open('model/standscaler.pkl', 'rb'))
ms = pickle.load(open('model/minmaxscaler.pkl', 'rb'))

# --- Initialize Flask app ---
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['Ph'])
        rainfall = float(request.form['Rainfall'])

        features = np.array([[N, P, K, temp, humidity, ph, rainfall]])
        scaled = sc.transform(ms.transform(np.round(features, 1)))

        prediction = model.predict(scaled)[0]

        crop_dict = {
            1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya",
            7: "Orange", 8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes",
            12: "Mango", 13: "Banana", 14: "Pomegranate", 15: "Lentil",
            16: "Blackgram", 17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
            20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
        }

        crop_name = crop_dict.get(prediction, "Unknown")
        result = f"🌾 Recommended Crop: {crop_name}"

        return render_template('index.html', result=result)

    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
