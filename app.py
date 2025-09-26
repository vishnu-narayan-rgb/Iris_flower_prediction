# this app.py is our streamlit web application

import numpy as np
import pandas as pd
import pickle
import streamlit as st

try:
    with open("iris.pkl", "rb") as file:
        model=pickle.load(file)
except FileNotFoundError:
    st.error("file not found")
    st.stop()
    

# code for title and small description of app
st.title("🌸 Iris flower prediction app")
st.markdown("This app predicts the species of flower")

st.divider()

# code for creating user inputs

st.header("Enter the Flower measurements in cm")

col1, col2=st.columns(2)
with col1:
    sepal_length=st.number_input("Sepal length",min_value=0.0, value=5.2, step=0.1)
    petal_length=st.number_input("petal length", min_value=0.0, value=4.8, step=0.1)

with col2:
    sepal_width=st.number_input("Sepal width", min_value=0.0, value=5.4, step=0.1)
    petal_width=st.number_input("petal width", min_value=0.0, value=4.2, step=0.1)


# code to create predict button that trigger the prediction

if st.button("Predict Species", use_container_width=True):

    input_data=np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    prediction=model.predict(input_data)
    #[0],[1],[2]
    iris_species_map={0:"Setosa", 1:"Versicolor", 2:"Virginica"}
    predicted_species=iris_species_map[prediction[0]]

    # display prediction in highlight box 
    st.success(f"The predicted species is: **{predicted_species}**")

    if predicted_species=="Setosa":
        st.image("https://upload.wikimedia.org/wikipedia/commons/5/56/Kosaciec_szczecinkowaty_Iris_setosa.jpg", caption="Iris setosa")
    
    elif predicted_species=="Versicolor":
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Iris_versicolor_3.jpg/1024px-Iris_versicolor_3.jpg", caption="Iris Versicolor")

    else:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Iris_virginica.jpg/1024px-Iris_virginica.jpg", caption="Iris virginica")


