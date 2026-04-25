#create model
from sklearn.linear_model import LinearRegression
import numpy as np
import joblib
import streamlit as st


# Sample Data
X = np.array([[1], [2], [3], [4], [5]])   # number
y = np.array([10, 20, 30, 40, 50])        # Output

# Train Model
model = LinearRegression()
model.fit(X, y)

# Save Model
joblib.dump(model, "model.pkl")
value = st.number_input("Enter value")

if st.button("Predict"):
    result = model.predict([[value]])
    st.write("Prediction:", result) 