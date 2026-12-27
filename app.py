from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUM = ["age", "bmi", "children"]
FEATURES = ["age", "is_female", "bmi", "children", "is_smoker",
            "region_southeast", "bmi_category_Obese"]


@st.cache_resource
def train():
    """Same steps as the notebook."""
    df = pd.read_csv(Path(__file__).parent / "insurance.csv").drop_duplicates()
    df["is_female"] = (df["sex"] == "female").astype(int)
    df["is_smoker"] = (df["smoker"] == "yes").astype(int)
    df["region_southeast"] = (df["region"] == "southeast").astype(int)
    df["bmi"] = df["bmi"].astype(int)          # notebook truncates these
    df["charges"] = df["charges"].astype(int)
    df["bmi_category_Obese"] = (df["bmi"] > 29.9).astype(int)

    scaler = StandardScaler()
    df[NUM] = scaler.fit_transform(df[NUM])
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["charges"], test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, scaler, r2_score(y_test, pred), mean_absolute_error(y_test, pred)


def estimate(model, scaler, age, sex, bmi, children, smoker, region):
    row = pd.DataFrame([{
        "age": age, "is_female": int(sex == "female"), "bmi": int(bmi),
        "children": children, "is_smoker": int(smoker),
        "region_southeast": int(region == "southeast"),
        "bmi_category_Obese": int(int(bmi) > 29.9),
    }])[FEATURES]
    row[NUM] = scaler.transform(row[NUM])
    return max(model.predict(row)[0], 0)


st.set_page_config(page_title="Insurance price estimator", page_icon="🩺",
                   layout="wide")
for key, value in {"base": "light", "primaryColor": "#5B52C7",
                   "backgroundColor": "#F5F4F2",
                   "secondaryBackgroundColor": "#E9E8EE",
                   "textColor": "#15131F"}.items():
    st._config.set_option(f"theme.{key}", value)
if "themed" not in st.session_state:   # reload once so the colors apply
    st.session_state.themed = True
    st.rerun()

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&display=swap');
.stApp {background: #A9A9F0;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"] {background: #F5F4F2; border-radius: 28px;
    margin: 3.5rem auto 2rem; padding: 2.5rem; width: calc(100% - 3rem);}
[data-testid="stSidebar"] {background: #E9E8EE;}
h1, h2, h3 {font-family: 'Instrument Serif', Georgia, serif !important;
    font-weight: 400 !important; color: #15131F;}
[data-testid="stMetric"] {background: #E9E8EE; border: none; border-radius: 20px;}
[data-testid="stColumn"]:first-child [data-testid="stMetric"] {
    background: linear-gradient(135deg, #B9B4F5, #EBC0E6);}
[data-testid="stMetricValue"] {font-family: 'Instrument Serif', Georgia, serif;}
</style>""", unsafe_allow_html=True)

st.title("🩺 Insurance price estimator")
st.write("Fill in your details on the left. The estimate updates as you type.")

try:
    model, scaler, r2, mae = train()
except FileNotFoundError:
    st.error("insurance.csv was not found. Put it in the same folder as app.py.")
    st.stop()

with st.sidebar:
    st.header("Your details")
    age = st.slider("Age", 18, 64, 30)
    sex = st.radio("Sex", ["male", "female"], horizontal=True)
    height = st.slider("Height (cm)", 120, 220, 170)
    weight = st.slider("Weight (kg)", 30, 200, 70)
    children = st.slider("Children", 0, 5, 0)
    region = st.selectbox(
        "Region", ["northeast", "northwest", "southeast", "southwest"])
    smoker = st.toggle("I smoke")

bmi = weight / (height / 100) ** 2
group = ("Underweight" if bmi < 18.5 else "Normal" if bmi < 25
         else "Overweight" if bmi < 30 else "Obese")
args = (model, scaler, age, sex, bmi, children)
price = estimate(*args, smoker, region)

a, b, c = st.columns(3)
a.metric("Yearly charge", f"${price:,.0f}", border=True)
b.metric("Monthly", f"${price / 12:,.0f}", border=True)
c.metric(f"BMI ({group})", f"{bmi:.1f}", border=True)

st.subheader("How smoking changes the estimate")
compare = pd.DataFrame(
    {"Yearly charge ($)": [estimate(*args, False, region),
                           estimate(*args, True, region)]},
    index=["Non-smoker", "Smoker"])
st.bar_chart(compare, horizontal=True, color="#8F87E8")

st.caption(f"This is only an estimate. On test data the model is off by about "
           f"${mae:,.0f} on average (R² {r2:.2f}).")
