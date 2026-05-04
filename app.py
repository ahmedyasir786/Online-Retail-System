import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="Retail Dashboard", layout="wide")

# ---------------- STYLING ---------------- #
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
    }

    section[data-testid="stSidebar"] {
        background: #1f1f2e;
        color: white;
    }

    .stButton>button {
        background: linear-gradient(45deg, #ff758c, #ff7eb3);
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-weight: bold;
    }

    [data-testid="metric-container"] {
        background-color: rgba(255,255,255,0.1);
        padding: 15px;
        border-radius: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("train.csv")
df.dropna(inplace=True)
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# ---------------- LOAD MODEL ---------------- #
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------- LOGIN SYSTEM ---------------- #
if "login" not in st.session_state:
    st.session_state.login = False

if not st.session_state.login:
    st.title("🔐 Login Page")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state.login = True
            st.success("Login Successful ✅")
            st.rerun()   # 🔥 FIX
        else:
            st.error("Invalid Credentials ❌")

    st.stop()

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Prediction"])

# ---------------- DASHBOARD ---------------- #
if page == "Dashboard":

    st.title("🛍️ Online Retail Dashboard")

    # Dataset Preview
    if st.checkbox("Show Dataset"):
        st.dataframe(df.head())

    # Filters
    st.sidebar.header("🔎 Filters")

    country = st.sidebar.multiselect(
        "Select Country",
        options=df['Country'].unique(),
        default=df['Country'].unique()[:3]
    )

    date_range = st.sidebar.date_input(
        "Select Date Range",
        [df['InvoiceDate'].min(), df['InvoiceDate'].max()]
    )

    start_date = pd.to_datetime(date_range[0])
    end_date = pd.to_datetime(date_range[1])

    filtered_df = df[
        (df['Country'].isin(country)) &
        (df['InvoiceDate'] >= start_date) &
        (df['InvoiceDate'] <= end_date)
    ].copy()

    # Metrics
    st.subheader("📊 Key Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("💰 Total Sales", f"{filtered_df['TotalPrice'].sum():,.0f}")
    col2.metric("📦 Total Orders", filtered_df.shape[0])
    col3.metric("🌍 Countries", filtered_df['Country'].nunique())

    # Charts
    st.subheader("📈 Visual Insights")

    col4, col5 = st.columns(2)

    top_products = filtered_df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).head(10)

    fig_bar = px.bar(
        x=top_products.values,
        y=top_products.index,
        orientation='h',
        title="Top 10 Products"
    )
    col4.plotly_chart(fig_bar, use_container_width=True)

    # FIX warning
    filtered_df['Month'] = filtered_df['InvoiceDate'].dt.to_period('M').astype(str)
    monthly_sales = filtered_df.groupby('Month')['TotalPrice'].sum().reset_index()

    fig_line = px.line(
        monthly_sales,
        x='Month',
        y='TotalPrice',
        title="Monthly Sales Trend"
    )
    col5.plotly_chart(fig_line, use_container_width=True)

    # Country Pie
    st.subheader("🌎 Country-wise Sales")

    country_sales = filtered_df.groupby('Country')['TotalPrice'].sum().reset_index()

    fig_country = px.pie(
        country_sales,
        names='Country',
        values='TotalPrice',
        title="Sales Distribution by Country"
    )
    st.plotly_chart(fig_country, use_container_width=True)

# ---------------- PREDICTION ---------------- #
elif page == "Prediction":

    st.title("🤖 Price Prediction")

    col1, col2 = st.columns(2)

    quantity = col1.number_input("Enter Quantity", min_value=1)
    price = col2.number_input("Enter Unit Price", min_value=1.0)

    if st.button("Predict"):
        input_data = pd.DataFrame([[quantity, price]], columns=["Quantity", "UnitPrice"])
        prediction = model.predict(input_data)

        st.success(f"💵 Predicted Total Price: {prediction[0]:.2f}")