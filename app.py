
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="StayWise | Hotel Intelligence",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="locked"
)

# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("hotel_cancellation_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(
        "Model tidak ditemukan. Pastikan file "
        "hotel_cancellation_model.pkl berada di folder yang sama."
    )
    st.stop()

@st.cache_data
def load_data():
    data = pd.read_csv("hotel_bookings.csv")

    # Membuat tanggal kedatangan
    data["arrival_date"] = pd.to_datetime(
        data["arrival_date_year"].astype(str) + "-" +
        data["arrival_date_month"] + "-" +
        data["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
        errors="coerce"
    )

    return data

try:
    df_eda = load_data()
except Exception as e:
    st.error(
        "Dataset hotel_bookings.xlsx tidak ditemukan "
        "atau gagal dibaca. Periksa file dan formatnya."
    )
    st.stop()

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    /* GENERAL */
    .stApp {
        background-color: #F4F7FB;
    }

    /* SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #14263D;
    width: 300px !important;
    min-width: 300px !important;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

    /* Sidebar navigation */
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        font-size: 15px !important;
        font-weight: 600 !important;
        padding: 8px 5px !important;
    }

    /* MAIN TITLE */
    .main-title {
        font-size: 30px;
        font-weight: 750;
        color: #14263D;
        margin-bottom: 3px;
    }

    .subtitle {
        color: #718096;
        font-size: 14px;
        margin-bottom: 25px;
    }

    /* METRIC CARD */
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 13px;
        border: 1px solid #E5EAF1;
        min-height: 115px;
    }

    .metric-label {
        color: #718096;
        font-size: 13px;
    }

    .metric-value {
        color: #14263D;
        font-size: 27px;
        font-weight: 750;
        margin-top: 8px;
    }

    /* SECTION TITLE */
    .section-title {
        color: #14263D;
        font-size: 19px;
        font-weight: 700;
        margin-top: 20px;
    }

    /* RESULT CARD */
    .result-card {
        background: white;
        padding: 25px;
        border-radius: 14px;
        border: 1px solid #E5EAF1;
        margin-top: 15px;
    }

    /* BUTTON */
    div.stButton > button {
        background-color: #087E8B;
        color: white;
        border-radius: 9px;
        border: none;
        padding: 10px 20px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #066873;
        color: white;
    }

    div[data-testid="stFormSubmitButton"] button {
        background-color: #087E8B;
        color: white;
        border-radius: 9px;
        font-weight: 600;
    }

    /* FOOTER */
    .footer {
        color: #94A3B8;
        font-size: 12px;
        text-align: center;
        margin-top: 45px;
    }
</style>
""", unsafe_allow_html=True)



# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
        <div style="padding: 12px 5px 20px 5px;">
            <div style="
                font-size: 29px;
                font-weight: 800;
                color: white;
                letter-spacing: 0.5px;
            ">
                🏨 StayWise
            </div>
            <div style="
                font-size: 11px;
                color: #AABBCD;
                letter-spacing: 1.5px;
                margin-top: 5px;
            ">
                HOTEL RESERVATION
            </div>
            <div style="
                font-size: 11px;
                color: #AABBCD;
                letter-spacing: 1.5px;
            ">
                INTELLIGENCE SYSTEM
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
        <div style="
            color: #91A7BD;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 1.5px;
            margin: 12px 0;
        ">
            MAIN MENU
        </div>
    """, unsafe_allow_html=True)

    menu = st.radio(
        "Navigation",
        [
            "📊  Dashboard Overview",
            "📈  EDA & Business Insights",
            "🔍  Cancellation Prediction",
            "🧠  Model Insights",
            "📋  Prediction History"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
        <div style="
            color: #91A7BD;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 1.5px;
            margin: 12px 0;
        ">
            MODEL INFORMATION
        </div>

        <div style="
            background: #203852;
            padding: 14px;
            border-radius: 10px;
            line-height: 2;
        ">
            <div style="color: #AABBCD; font-size: 12px;">
                Algorithm
            </div>
            <div style="color: white; font-size: 14px; font-weight: 600;">
                Random Forest
            </div>

            <div style="color: #AABBCD; font-size: 12px; margin-top: 8px;">
                Model Status
            </div>
            <div style="color: #5EE0B5; font-size: 14px; font-weight: 600;">
                ● Tuned Classifier
            </div>
        </div>

        <div style="
            color: #91A7BD;
            font-size: 11px;
            margin-top: 25px;
            text-align: center;
        ">
            StayWise Analytics © 2026
        </div>
    """, unsafe_allow_html=True)

# ==========================================
# 5. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# 6. DASHBOARD OVERVIEW
# ==========================================

if menu == "📊  Dashboard Overview":

    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Hotel reservation performance and business intelligence.'
        '</div>',
        unsafe_allow_html=True
    )

    # Menghitung KPI dari dataset asli
    total_reservasi = len(df_eda)
    total_batal = int(df_eda["is_canceled"].sum())
    total_berhasil = total_reservasi - total_batal
    cancellation_rate = total_batal / total_reservasi * 100

    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)

    kpis = [
        ("TOTAL RESERVATIONS", f"{total_reservasi:,}"),
        ("CANCELED BOOKINGS", f"{total_batal:,}"),
        ("SUCCESSFUL BOOKINGS", f"{total_berhasil:,}"),
        ("CANCELLATION RATE", f"{cancellation_rate:.2f}%")
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4], kpis
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Reservation Overview")

    # Perbandingan City Hotel dan Resort Hotel
    hotel_summary = (
        df_eda.groupby("hotel")
        .agg(
            total_reservasi=("is_canceled", "size"),
            total_batal=("is_canceled", "sum")
        )
        .reset_index()
    )

    hotel_summary["tidak_batal"] = (
        hotel_summary["total_reservasi"]
        - hotel_summary["total_batal"]
    )

    hotel_summary["cancellation_rate"] = (
        hotel_summary["total_batal"]
        / hotel_summary["total_reservasi"] * 100
    )

    col1, col2 = st.columns(2)

    with col1:
        fig_hotel = px.bar(
            hotel_summary,
            x="hotel",
            y=["total_batal", "tidak_batal"],
            barmode="group",
            title="Booking Status by Hotel",
            labels={
                "hotel": "Hotel Type",
                "value": "Number of Reservations",
                "variable": "Booking Status"
            },
            color_discrete_sequence=["#E76F51", "#087E8B"]
        )

        st.plotly_chart(
            fig_hotel,
            use_container_width=True
        )

    with col2:
        fig_rate = px.bar(
            hotel_summary,
            x="hotel",
            y="cancellation_rate",
            text="cancellation_rate",
            title="Cancellation Rate by Hotel",
            labels={
                "hotel": "Hotel Type",
                "cancellation_rate": "Cancellation Rate (%)"
            },
            color="hotel",
            color_discrete_sequence=["#087E8B", "#F4A261"]
        )

        fig_rate.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig_rate,
            use_container_width=True
        )

    # Tren reservasi bulanan
    monthly = (
        df_eda.dropna(subset=["arrival_date"])
        .groupby(
            pd.Grouper(key="arrival_date", freq="MS")
        )
        .agg(
            total_reservasi=("is_canceled", "size"),
            total_batal=("is_canceled", "sum")
        )
        .reset_index()
    )

    fig_trend = px.line(
        monthly,
        x="arrival_date",
        y="total_reservasi",
        markers=True,
        title="Monthly Reservation Trend",
        labels={
            "arrival_date": "Arrival Month",
            "total_reservasi": "Number of Reservations"
        }
    )

    fig_trend.update_traces(line_color="#087E8B")

    st.plotly_chart(
        fig_trend,
        use_container_width=True
    )

    st.markdown("### Key Business Insights")

    hotel_tertinggi = hotel_summary.loc[
        hotel_summary["cancellation_rate"].idxmax()
    ]

    st.info(
        f"Cancellation rate tertinggi terdapat pada "
        f"{hotel_tertinggi['hotel']} sebesar "
        f"{hotel_tertinggi['cancellation_rate']:.2f}%."
    )

    bulan_tertinggi = monthly.loc[
        monthly["total_reservasi"].idxmax()
    ]

    st.success(
        f"Jumlah reservasi tertinggi tercatat pada "
        f"{bulan_tertinggi['arrival_date'].strftime('%B %Y')} "
        f"dengan {int(bulan_tertinggi['total_reservasi']):,} reservasi."
    )

    # Model performance
    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("MODEL ACCURACY", "75.83%"),
        ("PRECISION", "69.14%"),
        ("RECALL", "61.25%"),
        ("F1-SCORE", "64.96%")
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    performance = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Score": [75.83, 69.14, 61.25, 64.96]
    })

    st.bar_chart(
        performance,
        x="Metric",
        y="Score",
        color="#087E8B"
    )

    st.info(
        "Model menggunakan Random Forest Classifier "
        "yang telah melalui proses hyperparameter tuning."
    )
# ==========================================
# 7. EDA & Business Insights
# ==========================================

elif menu == "📈  EDA & Business Insights":

    st.markdown(
        '<div class="main-title">EDA & Business Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore hotel reservation patterns and business findings.'
        '</div>',
        unsafe_allow_html=True
    )

    # ======================================
    # BUSINESS QUESTION 1
    # ======================================

    st.markdown("## 01. Booking Strategy Effectiveness")

    deposit_summary = (
        df_eda.groupby("deposit_type")
        .agg(
            total_reservasi=("is_canceled", "size"),
            total_batal=("is_canceled", "sum")
        )
        .reset_index()
    )

    deposit_summary["cancellation_rate"] = (
        deposit_summary["total_batal"]
        / deposit_summary["total_reservasi"] * 100
    )

    fig_deposit = px.bar(
        deposit_summary.sort_values(
            "cancellation_rate",
            ascending=False
        ),
        x="deposit_type",
        y="cancellation_rate",
        text="cancellation_rate",
        color="deposit_type",
        title="Cancellation Rate by Deposit Type",
        labels={
            "deposit_type": "Deposit Type",
            "cancellation_rate": "Cancellation Rate (%)"
        }
    )

    fig_deposit.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(
        fig_deposit,
        use_container_width=True
    )

    deposit_tertinggi = deposit_summary.loc[
        deposit_summary["cancellation_rate"].idxmax()
    ]

    st.info(
        f"Insight: {deposit_tertinggi['deposit_type']} "
        f"memiliki cancellation rate tertinggi sebesar "
        f"{deposit_tertinggi['cancellation_rate']:.2f}%."
    )

    st.divider()

    # ======================================
    # BUSINESS QUESTION 2
    # ======================================

    st.markdown("## 02. Guest Characteristics & Behavior")

    guest_data = df_eda.copy()

    guest_data["guest_type"] = guest_data[
        "is_repeated_guest"
    ].map({
        0: "New Guest",
        1: "Repeated Guest"
    })

    guest_summary = (
        guest_data.groupby("guest_type")
        .agg(
            total_reservasi=("is_canceled", "size"),
            total_batal=("is_canceled", "sum"),
            avg_special_requests=(
                "total_of_special_requests", "mean"
            ),
            avg_weekend_nights=(
                "stays_in_weekend_nights", "mean"
            ),
            avg_week_nights=(
                "stays_in_week_nights", "mean"
            )
        )
        .reset_index()
    )

    guest_summary["cancellation_rate"] = (
        guest_summary["total_batal"]
        / guest_summary["total_reservasi"] * 100
    )

    guest_summary["avg_stay"] = (
        guest_summary["avg_weekend_nights"]
        + guest_summary["avg_week_nights"]
    )

    col1, col2 = st.columns(2)

    with col1:

        fig_guest = px.bar(
            guest_summary,
            x="guest_type",
            y="cancellation_rate",
            text="cancellation_rate",
            title="Cancellation Rate by Guest Type",
            labels={
                "guest_type": "Guest Type",
                "cancellation_rate": "Cancellation Rate (%)"
            },
            color="guest_type"
        )

        fig_guest.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig_guest,
            use_container_width=True
        )

    with col2:

        fig_stay = px.bar(
            guest_summary,
            x="guest_type",
            y="avg_stay",
            text="avg_stay",
            title="Average Length of Stay",
            labels={
                "guest_type": "Guest Type",
                "avg_stay": "Average Nights"
            },
            color="guest_type"
        )

        fig_stay.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        st.plotly_chart(
            fig_stay,
            use_container_width=True
        )

    st.dataframe(
        guest_summary[
            [
                "guest_type",
                "total_reservasi",
                "cancellation_rate",
                "avg_stay",
                "avg_special_requests"
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ======================================
    # BUSINESS QUESTION 3
    # ======================================

    st.markdown("## 03. Room Allocation Optimization")

    room_data = df_eda.copy()

    room_data["room_match"] = (
        room_data["reserved_room_type"]
        == room_data["assigned_room_type"]
    )

    room_data["room_status"] = room_data[
        "room_match"
    ].map({
        True: "Same Room Type",
        False: "Different Room Type"
    })

    room_summary = (
        room_data.groupby(["hotel", "room_status"])
        .agg(
            total_reservasi=("is_canceled", "size"),
            total_batal=("is_canceled", "sum")
        )
        .reset_index()
    )

    room_summary["cancellation_rate"] = (
        room_summary["total_batal"]
        / room_summary["total_reservasi"] * 100
    )

    col1, col2 = st.columns(2)

    with col1:

        fig_room = px.bar(
            room_summary,
            x="hotel",
            y="total_reservasi",
            color="room_status",
            barmode="group",
            title="Room Allocation Comparison",
            labels={
                "hotel": "Hotel Type",
                "total_reservasi": "Reservations",
                "room_status": "Room Allocation"
            }
        )

        st.plotly_chart(
            fig_room,
            use_container_width=True
        )

    with col2:

        fig_room_cancel = px.bar(
            room_summary,
            x="hotel",
            y="cancellation_rate",
            color="room_status",
            barmode="group",
            title="Cancellation Rate by Room Allocation",
            labels={
                "hotel": "Hotel Type",
                "cancellation_rate": "Cancellation Rate (%)",
                "room_status": "Room Allocation"
            }
        )

        st.plotly_chart(
            fig_room_cancel,
            use_container_width=True
        )

    st.dataframe(
        room_summary,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Room type mismatch menunjukkan perbedaan antara "
        "tipe kamar yang dipesan dan diberikan. "
        "Perbedaan ini tidak otomatis menunjukkan upgrade "
        "atau downgrade."
    )

    st.divider()

    # ======================================
    # MONTHLY RESERVATION TREND
    # ======================================

    st.markdown("## 04. Monthly Reservation Trend")

    monthly_data = (
        df_eda.dropna(subset=["arrival_date"])
        .groupby(
            pd.Grouper(key="arrival_date", freq="MS")
        )
        .agg(
            total_reservasi=("is_canceled", "size"),
            total_batal=("is_canceled", "sum")
        )
        .reset_index()
    )

    monthly_data["cancellation_rate"] = (
        monthly_data["total_batal"]
        / monthly_data["total_reservasi"] * 100
    )

    fig_monthly = px.line(
        monthly_data,
        x="arrival_date",
        y="total_reservasi",
        markers=True,
        title="Monthly Reservation Volume",
        labels={
            "arrival_date": "Arrival Month",
            "total_reservasi": "Total Reservations"
        }
    )

    fig_monthly.update_traces(
        line_color="#087E8B"
    )

    st.plotly_chart(
        fig_monthly,
        use_container_width=True
    )

    fig_monthly_cancel = px.line(
        monthly_data,
        x="arrival_date",
        y="cancellation_rate",
        markers=True,
        title="Monthly Cancellation Rate",
        labels={
            "arrival_date": "Arrival Month",
            "cancellation_rate": "Cancellation Rate (%)"
        }
    )

    fig_monthly_cancel.update_traces(
        line_color="#E76F51"
    )

    st.plotly_chart(
        fig_monthly_cancel,
        use_container_width=True
    )

    st.success(
        "Seluruh visualisasi EDA dihitung langsung "
        "berdasarkan dataset hotel_booking.xlsx."
    )

# ==========================================
# 7. CANCELLATION PREDICTION
# ==========================================

elif menu == "🔍  Cancellation Prediction":

    st.markdown(
        '<div class="main-title">Cancellation Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Masukkan karakteristik reservasi untuk memperkirakan '
        'kemungkinan pembatalan.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        st.markdown("### 🏨 Hotel Information")

        col1, col2 = st.columns(2)

        with col1:
            hotel = st.selectbox(
                "Hotel Type",
                ["City Hotel", "Resort Hotel"]
            )

            lead_time = st.number_input(
                "Lead Time (days)",
                min_value=0,
                max_value=1000,
                value=30
            )

        with col2:
            deposit_type = st.selectbox(
                "Deposit Type",
                ["No Deposit", "Non Refund", "Refundable"]
            )

            previous_cancellations = st.number_input(
                "Previous Cancellations",
                min_value=0,
                max_value=100,
                value=0
            )

        st.markdown("### 👤 Guest Information")

        col3, col4 = st.columns(2)

        with col3:
            repeated_guest = st.selectbox(
                "Guest Type",
                ["New Guest", "Repeated Guest"]
            )

            weekend_nights = st.number_input(
                "Weekend Nights",
                min_value=0,
                max_value=50,
                value=1
            )

        with col4:
            week_nights = st.number_input(
                "Week Nights",
                min_value=0,
                max_value=50,
                value=2
            )

            special_requests = st.number_input(
                "Total Special Requests",
                min_value=0,
                max_value=20,
                value=0
            )

        st.markdown("### 🛏️ Room Information")

        reserved_room = st.selectbox(
            "Reserved Room Type",
            ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]
        )

        submitted = st.form_submit_button(
            "🔍 Analyze Reservation",
            use_container_width=True
        )

    if submitted:

        # Membentuk input sesuai fitur training
        input_data = pd.DataFrame([{
            "hotel": hotel,
            "lead_time": lead_time,
            "deposit_type": deposit_type,
            "previous_cancellations": previous_cancellations,
            "is_repeated_guest": (
                1 if repeated_guest == "Repeated Guest" else 0
            ),
            "stays_in_weekend_nights": weekend_nights,
            "stays_in_week_nights": week_nights,
            "total_of_special_requests": special_requests,
            "reserved_room_type": reserved_room
        }])

        # Prediksi
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        # Posisi kelas 1 dalam urutan probabilitas
        index_batal = list(model.classes_).index(1)
        probability_cancel = probabilities[index_batal]

        st.divider()
        st.markdown("### Prediction Result")

        if prediction == 1:
            st.error(
                "⚠️ Reservasi diprediksi berpotensi dibatalkan."
            )
            status = "Berpotensi Dibatalkan"
        else:
            st.success(
                "✅ Reservasi diprediksi tidak dibatalkan."
            )
            status = "Berpotensi Tidak Dibatalkan"

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Cancellation Probability",
                f"{probability_cancel * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Prediction Status",
                status
            )

        st.progress(float(probability_cancel))

        st.caption(
            "Probabilitas merupakan estimasi model, "
            "bukan kepastian bahwa reservasi akan dibatalkan."
        )

        # Simpan riwayat prediksi
        st.session_state.history.append({
            "Hotel": hotel,
            "Lead Time": lead_time,
            "Deposit Type": deposit_type,
            "Prediction": status,
            "Cancellation Probability": round(
                probability_cancel * 100, 2
            )
        })

# ==========================================
# 8. MODEL INSIGHTS
# ==========================================

elif menu == "🧠  Model Insights":

    st.markdown(
        '<div class="main-title">Model Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore the features contributing to cancellation predictions.'
        '</div>',
        unsafe_allow_html=True
    )

    # Mengambil feature importance
    preprocessor = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    categorical_columns = [
        "hotel",
        "deposit_type",
        "reserved_room_type"
    ]

    def get_original_feature(name):
        clean_name = name.split("__", 1)[-1]

        for col in categorical_columns:
            if clean_name.startswith(col + "_"):
                return col

        return clean_name

    importance_df["Original Feature"] = (
        importance_df["Feature"].apply(get_original_feature)
    )

    grouped_importance = (
        importance_df.groupby("Original Feature")["Importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    st.markdown("### Feature Importance")

    st.bar_chart(
        grouped_importance,
        x="Original Feature",
        y="Importance",
        color="#087E8B",
        horizontal=True
    )

    st.markdown("### Evaluation Metrics")

    evaluation = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Value (%)": [75.83, 69.14, 61.25, 64.96]
    })

    st.dataframe(
        evaluation,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Feature importance menunjukkan kontribusi relatif "
        "fitur dalam model, bukan hubungan sebab-akibat."
    )

# ==========================================
# 9. PREDICTION HISTORY
# ==========================================

elif menu == "📋  Prediction History":

    st.markdown(
        '<div class="main-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Review reservation predictions made during this session.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info(
            "Belum ada riwayat prediksi. "
            "Silakan lakukan prediksi terlebih dahulu."
        )

# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    StayWise Hotel Reservation Intelligence |
    Machine Learning Project | 2026
</div>
""", unsafe_allow_html=True)
