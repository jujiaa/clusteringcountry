import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

st.set_page_config(
    page_title="Country Clustering",
    page_icon="🌍",
    layout="wide"
)

MODEL_PATH = "country_clustering_models.joblib"

DATA_URL = "https://raw.githubusercontent.com/tejj2509/Project-Clustering-On-Country-Data/main/Country-data.csv"

# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    bundle = load_model()
except Exception as e:
    st.error("Gagal memuat model. Periksa file joblib dan versi library.")
    st.exception(e)
    st.stop()

features = bundle["features"]
models = bundle["models"]

# =========================
# LOAD DATA
# =========================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

try:
    df = load_data()
    X = df[features].copy()

    X_transform = bundle["transformer"].transform(X)
    X_scaled = bundle["scaler"].transform(X_transform)

except Exception as e:
    st.error("Dataset gagal dimuat.")
    st.exception(e)
    st.stop()

# =========================
# PREDICTION
# =========================

df_result = df.copy()

for name, model in models.items():
    df_result[f"Cluster {name}"] = model.predict(X_scaled)

# =========================
# HEADER
# =========================

st.title("🌍 Country Clustering Dashboard")

st.write(
    "Analisis pengelompokan 167 negara berdasarkan "
    "indikator sosial, ekonomi, dan kesehatan "
    "menggunakan algoritma K-Means dan K-Medoids."
)

st.divider()

# =========================
# SIDEBAR
# =========================

st.sidebar.title("Menu Navigasi")

menu = st.sidebar.radio(
    "Pilih Halaman",
    [
        "Dashboard",
        "Hasil K-Means",
        "Hasil K-Medoids",
        "Prediksi Negara",
        "Perbandingan Model",
        "Tentang Proyek"
    ]
)

# =========================
# DASHBOARD
# =========================

if menu == "Dashboard":

    st.header("Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric("Jumlah Negara", len(df))
    c2.metric("Jumlah Indikator", len(features))
    c3.metric("Algoritma", "2")

    st.subheader("Dataset Negara")

    st.dataframe(df, use_container_width=True)

    st.subheader("Distribusi Cluster")

    pilihan = st.selectbox(
        "Pilih Algoritma",
        ["K-Means", "K-Medoids"]
    )

    cluster_col = f"Cluster {pilihan}"

    counts = (
        df_result[cluster_col]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    counts.columns = ["Cluster", "Jumlah Negara"]

    fig = px.bar(
        counts,
        x="Cluster",
        y="Jumlah Negara",
        color="Cluster",
        text="Jumlah Negara",
        title=f"Distribusi Cluster {pilihan}"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================
# HASIL K-MEANS / K-MEDOIDS
# =========================

elif menu in ["Hasil K-Means", "Hasil K-Medoids"]:

    algorithm = menu.replace("Hasil ", "")
    cluster_col = f"Cluster {algorithm}"

    st.header(f"Hasil Clustering {algorithm}")

    st.metric(
        "Jumlah Cluster",
        df_result[cluster_col].nunique()
    )

    st.subheader("Daftar Negara Berdasarkan Cluster")

    selected = st.selectbox(
        "Pilih Cluster",
        ["Semua"] + [
            str(int(x))
            for x in sorted(df_result[cluster_col].unique())
        ]
    )

    result = df_result.copy()

    if selected != "Semua":
        result = result[
            result[cluster_col] == int(selected)
        ]

    st.dataframe(
        result[["country", cluster_col] + features],
        use_container_width=True
    )

    st.subheader("Profil Rata-rata Cluster")

    profile = (
        df_result.groupby(cluster_col)[features]
        .mean()
        .round(2)
    )

    st.dataframe(profile, use_container_width=True)

    st.subheader("Visualisasi PCA")

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(X_scaled)

    plot_df = pd.DataFrame({
        "PCA 1": coordinates[:, 0],
        "PCA 2": coordinates[:, 1],
        "Country": df["country"],
        "Cluster": df_result[cluster_col].astype(str)
    })

    fig = px.scatter(
        plot_df,
        x="PCA 1",
        y="PCA 2",
        color="Cluster",
        hover_name="Country",
        title=f"Visualisasi Cluster {algorithm}"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================
# PREDIKSI NEGARA BARU
# =========================

elif menu == "Prediksi Negara":

    st.header("Prediksi Cluster Negara Baru")

    st.write(
        "Masukkan sembilan indikator untuk mengetahui "
        "kelompok negara berdasarkan kedua algoritma."
    )

    defaults = {
        "child_mort": 38.27,
        "exports": 41.10,
        "health": 6.81,
        "imports": 46.89,
        "income": 17144.0,
        "inflation": 7.78,
        "life_expec": 70.55,
        "total_fer": 2.94,
        "gdpp": 12964.0
    }

    labels = {
        "child_mort": "Child Mortality",
        "exports": "Exports",
        "health": "Health",
        "imports": "Imports",
        "income": "Income",
        "inflation": "Inflation",
        "life_expec": "Life Expectancy",
        "total_fer": "Total Fertility",
        "gdpp": "GDP per Capita"
    }

    with st.form("prediction_form"):

        country_name = st.text_input(
            "Nama Negara",
            value="Negara Baru"
        )

        values = {}

        cols = st.columns(3)

        for i, feature in enumerate(features):

            with cols[i % 3]:

                values[feature] = st.number_input(
                    labels.get(feature, feature),
                    value=float(defaults[feature]),
                    format="%.2f"
                )

        submit = st.form_submit_button(
            "Prediksi Cluster",
            use_container_width=True
        )

    if submit:

        new_data = pd.DataFrame(
            [values],
            columns=features
        )

        transformed = bundle["transformer"].transform(new_data)
        scaled = bundle["scaler"].transform(transformed)

        kmeans_result = models["K-Means"].predict(scaled)[0]
        kmedoids_result = models["K-Medoids"].predict(scaled)[0]

        st.success(f"Prediksi untuk {country_name} berhasil!")

        c1, c2 = st.columns(2)

        c1.metric(
            "Hasil K-Means",
            f"Cluster {kmeans_result}"
        )

        c2.metric(
            "Hasil K-Medoids",
            f"Cluster {kmedoids_result}"
        )

        st.info(
            "Nomor cluster merupakan label hasil algoritma, "
            "bukan urutan tingkat kebutuhan negara."
        )


# =========================
# PERBANDINGAN MODEL
# =========================

elif menu == "Perbandingan Model":

    st.header("Perbandingan Algoritma")

    metrics = {}

    for name in ["K-Means", "K-Medoids"]:

        labels = models[name].predict(X_scaled)

        metrics[name] = {
            "Silhouette Score": silhouette_score(
                X_scaled, labels
            ),
            "Davies-Bouldin Index": davies_bouldin_score(
                X_scaled, labels
            ),
            "Calinski-Harabasz Score": calinski_harabasz_score(
                X_scaled, labels
            )
        }

    comparison = pd.DataFrame(metrics).T

    st.dataframe(
        comparison.round(4),
        use_container_width=True
    )

    st.subheader("Visualisasi Perbandingan")

    chart_data = comparison.reset_index(names="Algoritma")

    chart_data = chart_data.melt(
        id_vars="Algoritma",
        var_name="Metrik",
        value_name="Nilai"
    )

    fig = px.bar(
        chart_data,
        x="Metrik",
        y="Nilai",
        color="Algoritma",
        barmode="group",
        text_auto=".4f"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Silhouette semakin tinggi semakin baik. "
        "Davies-Bouldin semakin rendah semakin baik. "
        "Calinski-Harabasz semakin tinggi semakin baik."
    )


# =========================
# TENTANG PROYEK
# =========================

elif menu == "Tentang Proyek":

    st.header("Tentang Proyek")

    st.write("""
    Proyek ini bertujuan mengelompokkan negara berdasarkan
    indikator sosial, ekonomi, dan kesehatan.

    Dataset terdiri dari 167 negara dan 9 indikator.

    **Preprocessing:**
    - PowerTransformer (Yeo-Johnson)
    - StandardScaler

    **Algoritma:**
    - K-Means
    - K-Medoids

    **Evaluasi:**
    - Silhouette Score
    - Davies-Bouldin Index
    - Calinski-Harabasz Score
    """)

    st.subheader("Parameter Model")

    st.json(bundle["model_parameters"])

    st.write(
        "Versi Scikit-learn saat model dibuat:",
        bundle["sklearn_version"]
    )

st.divider()

st.caption(
    "Country Clustering Dashboard | Proyek Akhir Sains Data"
)
