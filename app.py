import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

st.set_page_config(page_title="Sales Prediction Pro", page_icon="📊")
st.title("📊 Sales Prediction System (Pro + Saved Model)")

MODEL_FILE = "sales_model.pkl"

uploaded = st.file_uploader("Upload CSV (TV, Radio, Newspaper, Sales)", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
else:
    df = pd.read_csv("Advertising.csv")

st.write("### Dataset Preview")
st.dataframe(df.head())

X = df[['TV','Radio','Newspaper']]
y = df['Sales']

if os.path.exists(MODEL_FILE):

    with open(MODEL_FILE,"rb") as f:
        model = pickle.load(f)

    st.success("✅ Model Loaded From Disk")

else:

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    lr = LinearRegression()
    rf = RandomForestRegressor(random_state=42)

    lr.fit(X_train,y_train)
    rf.fit(X_train,y_train)

    lr_score = r2_score(y_test, lr.predict(X_test))
    rf_score = r2_score(y_test, rf.predict(X_test))

    model = rf if rf_score > lr_score else lr

    with open(MODEL_FILE,"wb") as f:
        pickle.dump(model,f)

    st.success("💾 Model Trained & Saved")

st.sidebar.header("Advertising Budget")

tv = st.sidebar.slider("TV Spend",0,300,120)
radio = st.sidebar.slider("Radio Spend",0,60,25)
news = st.sidebar.slider("Newspaper Spend",0,100,20)

pred = model.predict([[tv,radio,news]])

st.subheader("📈 Predicted Sales")
st.success(round(pred[0],2))

st.write("### Feature Importance")

if hasattr(model,"feature_importances_"):
    importance = model.feature_importances_
else:
    importance = abs(model.coef_)

fig, ax = plt.subplots()
ax.bar(X.columns, importance)
st.pyplot(fig)

st.caption("Machine Learning Based Sales Forecasting System")
