import streamlit as st
import pickle
import numpy as np

# -------------------- Load Model --------------------

model = pickle.load(open("logistic_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

print("Scaler expects:", scaler.n_features_in_)
print("Model expects:", model.n_features_in_)
# -------------------- Page --------------------

st.set_page_config(
    page_title="Online Shopper Prediction",
    page_icon="🛒",
    layout="centered"
)

# -------------------- CSS --------------------

st.markdown("""
<style>

.stApp{
background:linear-gradient(to right,#E3F2FD,#FFFFFF);
}

.title{
text-align:center;
font-size:40px;
font-weight:bold;
color:#1565C0;
}

.sub{
text-align:center;
font-size:18px;
color:gray;
margin-bottom:20px;
}

div.stButton > button{
background:#1565C0;
color:white;
height:55px;
width:100%;
font-size:20px;
border-radius:12px;
border:none;
}

div.stButton > button:hover{
background:#0D47A1;
color:white;
}

</style>
""", unsafe_allow_html=True)

st.markdown('<p class="title">🛒 Online Shopper Purchase Prediction</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Predict whether a customer will purchase a product</p>', unsafe_allow_html=True)

st.divider()

# -------------------- Month --------------------

months = {
    "Feb":0,
    "Mar":1,
    "May":2,
    "June":3,
    "Jul":4,
    "Aug":5,
    "Sep":6,
    "Oct":7,
    "Nov":8,
    "Dec":9
}

# -------------------- Visitor --------------------

visitors = {
    "Returning Visitor":0,
    "New Visitor":1,
    "Other":2
}

col1,col2 = st.columns(2)

with col1:

    month = st.selectbox(
        "📅 Month",
        list(months.keys())
    )

    visitor = st.selectbox(
        "👤 Visitor Type",
        list(visitors.keys())
    )

    weekend = st.selectbox(
        "📆 Weekend",
        ["No","Yes"]
    )

    product = st.slider(
        "🛍 Product Related Pages",
        0,
        800,
        100
    )

with col2:

    duration = st.slider(
        "⏰ Product Duration",
        0,
        7000,
        500
    )

    bounce = st.slider(
        "📉 Bounce Rate",
        0.00,
        0.20,
        0.02
    )

    exitrate = st.slider(
        "🚪 Exit Rate",
        0.00,
        0.20,
        0.05
    )

    pagevalue = st.slider(
        "💰 Page Value",
        0.0,
        400.0,
        10.0
    )

st.write("")
# -------------------- Prediction --------------------

if st.button("🛒 Predict Purchase"):

    month_value = months[month]
    visitor_value = visitors[visitor]
    weekend_value = 1 if weekend == "Yes" else 0

    sample = np.array([[
        product,
        duration,
        bounce,
        exitrate,
        pagevalue,
        month_value,
        visitor_value,
        weekend_value
    ]])

    sample = scaler.transform(sample)

    prediction = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)
    probability = float(probabilities[0][prediction])
    st.divider()

    if prediction == 1:

        st.success("🎉 Customer is likely to Purchase!")

        st.metric(
            label="Prediction Confidence",
            value=f"{probability*100:.2f}%"
        )

        st.balloons()

    else:

        st.error("❌ Customer is NOT likely to Purchase")

        st.metric(
            label="Prediction Confidence",
            value=f"{probability*100:.2f}%"
        )

# -------------------- Footer --------------------

st.markdown("---")
st.markdown(
    "<center><b>Developed using Logistic Regression | Streamlit</b></center>",
    unsafe_allow_html=True
)