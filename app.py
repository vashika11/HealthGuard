from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("health_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = int(request.form['age'])
        bmi = float(request.form['bmi'])
        bp = int(request.form['bp'])
        glucose = int(request.form['glucose'])
        stress = int(request.form['stress'])

        features = np.array([[age, bmi, bp, glucose, stress]])
        prediction = model.predict(features)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Health Risk: {prediction}"
        )

    except:
        return render_template(
            "index.html",
            prediction_text="Error: Please enter valid numbers!"
        )

if __name__ == "__main__":
    app.run(debug=True)
