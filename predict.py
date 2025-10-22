import joblib
import pandas as pd

# Load the trained model
model = joblib.load("random_forest_model.pkl")

def predict_solubility(input_features):
    """
    input_features: list of molecular descriptors (same order as training)
    """
    input_df = pd.DataFrame([input_features], columns=model.feature_names_in_)
    prediction = model.predict(input_df)[0]
    return prediction

if __name__ == "__main__":
    # Example input (replace with real values from your dataset)
    example_input = [180.16, 2.5, 1, 2]  # <-- Only 4 values, not 40
    print("Input Features:", example_input)
    print("Predicted logS:", predict_solubility(example_input))
