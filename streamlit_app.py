import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# ── Page Config ──
st.set_page_config(
    page_title="Voyage Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #e6edf3; }
    .main { background-color: #0d1117; }
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-val { font-size: 28px; font-weight: 800; color: #58a6ff; }
    .metric-lbl { font-size: 13px; color: #8b949e; margin-top: 4px; }
    .section-header {
        font-size: 18px;
        font-weight: 700;
        color: #e6edf3;
        padding: 12px 0 8px;
        border-bottom: 2px solid #58a6ff44;
        margin-bottom: 20px;
    }
    .result-box {
        background: #0d1f12;
        border: 1px solid #3fb95044;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    .result-price { font-size: 48px; font-weight: 800; color: #3fb950; }
    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSlider"] label { color: #8b949e !important; font-size: 13px !important; }
    .stButton > button {
        background: linear-gradient(135deg, #58a6ff, #388bfd) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Data ──
@st.cache_data
def load_data():
    flights = pd.read_csv(r'D:\voyage-analytics\flights.csv')
    hotels  = pd.read_csv(r'D:\voyage-analytics\hotels.csv')
    users   = pd.read_csv(r'D:\voyage-analytics\users.csv')
    return flights, hotels, users

# ── Load Models ──
@st.cache_resource
def load_models():
    flight_model  = joblib.load(r'D:\voyage-analytics\models\flight_price_model.pkl')
    gender_model  = joblib.load(r'D:\voyage-analytics\models\gender_model.pkl')
    hotel_model   = joblib.load(r'D:\voyage-analytics\models\hotel_model.pkl')
    return flight_model, gender_model, hotel_model

flights, hotels, users = load_data()
flight_model, gender_model, hotel_model = load_models()

# ── Encoders ──
le_from     = LabelEncoder().fit(flights['from'])
le_to       = LabelEncoder().fit(flights['to'])
le_ftype    = LabelEncoder().fit(flights['flightType'])
le_agency   = LabelEncoder().fit(flights['agency'])

le_company  = LabelEncoder().fit(users['company'])
le_letter   = LabelEncoder().fit(users['name'].str.split().str[0].str[-1].str.lower())
le_fname    = LabelEncoder().fit(users['name'].str.split().str[0])

merged      = hotels.merge(users, left_on='userCode', right_on='code', how='left').dropna()
le_place    = LabelEncoder().fit(merged['place'])
le_hotel    = LabelEncoder().fit(merged['name_x'])
le_gender_h = LabelEncoder().fit(merged['gender'])
le_comp_h   = LabelEncoder().fit(merged['company'])

# ════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════
st.sidebar.markdown("## ✈️ Voyage Analytics")
st.sidebar.markdown("<small style='color:#8b949e'>MLOps Production System</small>", unsafe_allow_html=True)
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "🏠 Dashboard",
    "✈️ Flight Price Predictor",
    "👤 Gender Classifier",
    "🏨 Hotel Recommender"
])

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size:12px; color:#8b949e'>
🟢 All Models Live<br>
📊 2.7L+ Training Records<br>
🎯 R² = 1.0000
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════
# PAGE 1: DASHBOARD
# ════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown("# ✈️ Voyage Analytics Dashboard")
    st.markdown("<p style='color:#8b949e'>MLOps Production System — Real-time Travel Intelligence</p>", unsafe_allow_html=True)
    st.markdown("---")

    # Stats
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-val">2.7L+</div><div class="metric-lbl">Flight Records</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-val">40K+</div><div class="metric-lbl">Hotel Bookings</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-val">1,340</div><div class="metric-lbl">Users</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-val">100%</div><div class="metric-lbl">Model Accuracy</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">✈️ Flight Price Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 3), facecolor='#161b22')
        ax.set_facecolor('#0d1117')
        ax.hist(flights['price'], bins=50, color='#58a6ff', alpha=0.8, edgecolor='#0d1117')
        ax.axvline(flights['price'].mean(), color='#f78166', linestyle='--', linewidth=1.5, label=f"Mean: {flights['price'].mean():.0f}")
        ax.tick_params(colors='#8b949e')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(fontsize=8, labelcolor='white', facecolor='#161b22')
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown('<div class="section-header">🏨 Top Hotels by Bookings</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 3), facecolor='#161b22')
        ax2.set_facecolor('#0d1117')
        top_hotels = hotels['name'].value_counts().head(8)
        colors = ['#58a6ff','#3fb950','#f78166','#d2a8ff','#ffa657','#79b8ff','#56d364','#ff7b72']
        ax2.barh(top_hotels.index, top_hotels.values, color=colors, alpha=0.85)
        ax2.tick_params(colors='#8b949e')
        ax2.spines['bottom'].set_color('#30363d')
        ax2.spines['left'].set_color('#30363d')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">🏢 Agency Market Share</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(5, 3), facecolor='#161b22')
        agency_counts = flights['agency'].value_counts()
        ax3.pie(agency_counts.values, labels=agency_counts.index,
                autopct='%1.1f%%', colors=['#58a6ff','#3fb950','#f78166'],
                startangle=90)
        for text in ax3.texts:
            text.set_color('white')
        ax3.set_facecolor('#161b22')
        fig3.patch.set_facecolor('#161b22')
        plt.tight_layout()
        st.pyplot(fig3)

    with col4:
        st.markdown('<div class="section-header">👥 User Gender Split</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(5, 3), facecolor='#161b22')
        gender_counts = users[users['gender'] != 'none']['gender'].value_counts()
        ax4.bar(gender_counts.index, gender_counts.values,
                color=['#f78166','#58a6ff'], alpha=0.85, edgecolor='#0d1117')
        ax4.tick_params(colors='#8b949e')
        ax4.set_facecolor('#0d1117')
        ax4.spines['bottom'].set_color('#30363d')
        ax4.spines['left'].set_color('#30363d')
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig4)

# ════════════════════════════════════════
# PAGE 2: FLIGHT PRICE PREDICTOR
# ════════════════════════════════════════
elif page == "✈️ Flight Price Predictor":
    st.markdown("# ✈️ Flight Price Predictor")
    st.markdown("<p style='color:#8b949e'>Predict flight price using Random Forest model</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        from_city   = st.selectbox("From (City)", sorted(flights['from'].unique()))
        flight_type = st.selectbox("Flight Type", flights['flightType'].unique())
        distance    = st.number_input("Distance (km)", min_value=100, max_value=1000, value=676)
        month       = st.selectbox("Month", list(range(1, 13)), index=8)

    with col2:
        to_city     = st.selectbox("To (City)", sorted(flights['to'].unique()))
        agency      = st.selectbox("Agency", flights['agency'].unique())
        flight_time = st.number_input("Flight Time (hrs)", min_value=0.5, max_value=3.0, value=1.76, step=0.1)
        dayofweek   = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict Flight Price"):
        dow_map = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
        features = np.array([[
            le_from.transform([from_city])[0],
            le_to.transform([to_city])[0],
            le_ftype.transform([flight_type])[0],
            flight_time, distance,
            le_agency.transform([agency])[0],
            month, dow_map[dayofweek]
        ]])
        price = flight_model.predict(features)[0]
        st.markdown(f"""
        <div class="result-box">
            <div style='font-size:13px; color:#8b949e; text-transform:uppercase; letter-spacing:1px'>Predicted Price</div>
            <div class="result-price">$ {price:,.2f}</div>
            <div style='color:#8b949e; margin-top:8px'>{from_city} → {to_city} · {flight_type} · {agency}</div>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════
# PAGE 3: GENDER CLASSIFIER
# ════════════════════════════════════════
elif page == "👤 Gender Classifier":
    st.markdown("# 👤 Gender Classifier")
    st.markdown("<p style='color:#8b949e'>Predict user gender from name & profile — 87% accuracy</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        name    = st.text_input("Full Name", value="Roy Braun")
        age     = st.slider("Age", min_value=18, max_value=70, value=30)
    with col2:
        company = st.selectbox("Company", sorted(users['company'].unique()))

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict Gender"):
        try:
            first_name = name.strip().split()[0]
            last_letter = first_name[-1].lower()

            comp_enc  = le_company.transform([company])[0] if company in le_company.classes_ else 0
            fname_enc = le_fname.transform([first_name])[0] if first_name in le_fname.classes_ else 0
            letter_enc = le_letter.transform([last_letter])[0] if last_letter in le_letter.classes_ else 0

            features = np.array([[age, comp_enc,
                                   len(name), len(first_name),
                                   len(name.split()[-1]),
                                   letter_enc, fname_enc]])
            prediction = gender_model.predict(features)[0]
            color = "#f78166" if prediction == "female" else "#58a6ff"
            icon  = "👩" if prediction == "female" else "👨"

            st.markdown(f"""
            <div class="result-box">
                <div style='font-size:64px'>{icon}</div>
                <div style='font-size:32px; font-weight:800; color:{color}; margin-top:8px'>{prediction.upper()}</div>
                <div style='color:#8b949e; margin-top:8px'>{name} · Age {age} · {company}</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error: {e}")

# ════════════════════════════════════════
# PAGE 4: HOTEL RECOMMENDER
# ════════════════════════════════════════
elif page == "🏨 Hotel Recommender":
    st.markdown("# 🏨 Hotel Recommender")
    st.markdown("<p style='color:#8b949e'>Get personalized hotel recommendations based on your profile</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        place   = st.selectbox("Destination", sorted(merged['place'].unique()))
        gender  = st.selectbox("Gender", ["male", "female"])
        age     = st.slider("Age", min_value=18, max_value=70, value=30)
    with col2:
        days    = st.number_input("Number of Days", min_value=1, max_value=30, value=3)
        price   = st.number_input("Budget per Night ($)", min_value=50, max_value=1000, value=300)
        company = st.selectbox("Company", sorted(merged['company'].unique()))

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🏨 Get Hotel Recommendation"):
        try:
            features = np.array([[
                le_place.transform([place])[0],
                days, price,
                le_gender_h.transform([gender])[0],
                age,
                le_comp_h.transform([company])[0]
            ]])
            pred = hotel_model.predict(features)[0]
            hotel_name = le_hotel.inverse_transform([pred])[0]

            # Hotel stats
            hotel_data = hotels[hotels['name'] == hotel_name]
            avg_price  = hotel_data['price'].mean()
            avg_days   = hotel_data['days'].mean()
            total_bookings = len(hotel_data)

            st.markdown(f"""
            <div class="result-box">
                <div style='font-size:13px; color:#8b949e; text-transform:uppercase; letter-spacing:1px'>Recommended Hotel</div>
                <div style='font-size:40px; font-weight:800; color:#3fb950; margin:12px 0'>🏨 {hotel_name}</div>
                <div style='color:#8b949e'>{place} · {days} nights · Budget ${price}/night</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-val">${avg_price:.0f}</div><div class="metric-lbl">Avg Price/Night</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_days:.1f}</div><div class="metric-lbl">Avg Stay (days)</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><div class="metric-val">{total_bookings}</div><div class="metric-lbl">Total Bookings</div></div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error: {e}")