
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Clustering Fasilitas Pendidikan",
    page_icon="📚",
    layout="wide"
)

# Memuat model
model = joblib.load('model_kmeans.pkl')
scaler = joblib.load('scaler.pkl')
kategori = joblib.load('kategori_cluster.pkl')

kolom = [
    'SD',
    'SMP',
    'SMU',
    'SMK',
    'Perguruan Tinggi'
]

st.title("📚 Pengelompokan Fasilitas Pendidikan Desa")
st.subheader("Provinsi di Indonesia Tahun 2025")

st.write("""
Aplikasi ini digunakan untuk mengelompokkan provinsi
berdasarkan jumlah desa yang memiliki fasilitas pendidikan
menggunakan algoritma K-Means Clustering.
""")

st.divider()

# Upload data
st.header("1. Upload Dataset")

file = st.file_uploader(
    "Upload file Excel hasil penelitian",
    type=['xlsx']
)

if file is not None:

    df = pd.read_excel(file)

    st.write("Data yang diupload:")
    st.dataframe(df)

    if all(c in df.columns for c in kolom):

        X = df[kolom]

        hasil_normalisasi = scaler.transform(X)

        hasil_prediksi = model.predict(
            hasil_normalisasi
        )

        df['Cluster'] = hasil_prediksi

        df['Kategori'] = df['Cluster'].map(
            kategori
        )

        st.divider()

        st.header("2. Hasil Clustering")

        st.dataframe(df)

        st.header("3. Jumlah Provinsi Setiap Cluster")

        jumlah = df['Kategori'].value_counts()

        st.bar_chart(jumlah)

        st.header("4. Karakteristik Cluster")

        karakteristik = df.groupby('Kategori')[kolom].mean()

        st.dataframe(karakteristik)

        st.header("5. Visualisasi Hasil")

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.heatmap(
            karakteristik,
            annot=True,
            fmt='.1f',
            cmap='YlGnBu',
            ax=ax
        )

        ax.set_title('Rata-rata Fasilitas Pendidikan')
        st.pyplot(fig)

        # Download hasil
        st.header("6. Download Hasil")

        hasil_excel = df.to_excel(
            index=False,
            engine='openpyxl'
        )

        import io

        output = io.BytesIO()

        with pd.ExcelWriter(
            output,
            engine='openpyxl'
        ) as writer:

            df.to_excel(
                writer,
                index=False
            )

        st.download_button(
            label="Download Hasil Clustering",
            data=output.getvalue(),
            file_name="hasil_clustering.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    else:

        st.error(
            "Kolom dataset tidak sesuai dengan atribut penelitian."
        )

st.divider()

st.caption(
    "Penelitian K-Means Clustering | Fasilitas Pendidikan Desa 2025"
)
