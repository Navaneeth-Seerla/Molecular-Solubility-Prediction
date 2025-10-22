from flask import Flask, request, render_template
import joblib

# Load the trained model
model = joblib.load("random_forest_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values from the form
        features = [float(x) for x in request.form.values()]
        
        # Reshape for model prediction
        prediction = model.predict([features])[0]
        
        return render_template("index.html", 
                               prediction_text=f"Predicted Solubility (logS): {prediction:.2f}")
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
