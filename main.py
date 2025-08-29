import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
import warnings
import plotly.express as px
import plotly.graph_objects as go
import json
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from country_mapping import COUNTRY_MAPPING

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Analisis Ekspor Indonesia", layout="wide")

# ---------- 1. Load & Preprocessing Data HS Code ----------
@st.cache_data
def load_hscode_data():
    """Load and preprocess HS code dataset"""
    hscode_dataset = pd.read_csv("dataset/wits.csv")
    hscode_dataset.columns = ['raw']
    hscode_dataset = hscode_dataset[~hscode_dataset['raw'].str.contains("Total", case=False, na=False)]
    hscode_dataset[['ProductCode', 'ProductName']] = hscode_dataset['raw'].str.split(' -- ', expand=True)
    hscode_dataset = hscode_dataset.dropna(subset=['ProductCode', 'ProductName']).reset_index(drop=True)
    hscode_dataset['ProductName'] = hscode_dataset['ProductName'].str.lower()
    return hscode_dataset

hscode_dataset = load_hscode_data()

st.title("📊 Analisis Peluang Ekspor Indonesia")
st.subheader("Daftar Sample HS Code")
st.dataframe(hscode_dataset[['ProductCode', 'ProductName']].head(1000))

# ---------- 2. Input HS Code & Load Data Ekspor-Impor ----------
hs = st.selectbox(
    f"Pilih HS Code (01-{len(hscode_dataset)}):", 
    ["01", "02", "03", "04", "05"], 
    index=0
)
hs = int(hs)

@st.cache_data
def load_trade_data(hs_code):
    """Load and preprocess export/import data for given HS code"""
    file_map = {
        1: ("dataset/hs01.csv", "dataset/hs01import.csv"),
        2: ("dataset/hs02.csv", "dataset/hs02import.csv"),
        3: ("dataset/hs3.csv", "dataset/hs03import.csv"),
        4: ("dataset/hs04.csv", "dataset/hs04import.csv"),
        5: ("dataset/hs05.csv", "dataset/hs05import.csv"),
    }
    
    df_export = pd.read_csv(file_map[hs_code][0], dtype={"ProductCode": str})
    df_import = pd.read_csv(file_map[hs_code][1], dtype={"ProductCode": str})
    
    # Filter: only Indonesia as reporter for exports; imports exclude Indonesia
    df_export = df_export[(df_export["ReporterCode"] == 360) & (df_export["PartnerName"] != "World")]
    df_import = df_import[(df_import["ReporterCode"] != 360) & (df_import["PartnerName"] != "World")]

    #rubah dari 2,023 menjadi 2023
    df_export["Year"] = df_export["Year"].astype(str).str.replace(",", "").astype(int)
    df_import["Year"] = df_import["Year"].astype(str).str.replace(",", "").astype(int)

    return df_export, df_import

df_export, df_import = load_trade_data(hs)

st.subheader("Contoh Data Ekspor (Sample)")
st.dataframe(df_export.head())

# ---------- 3. Agregasi ----------
@st.cache_data
def aggregate_trade_data(df_export, df_import):
    """Aggregate trade data by country"""
    df_export_agg = df_export.groupby("PartnerName")["TradeValue in 1000 USD"].sum().reset_index()
    df_export_agg.columns = ["Country", "ExportFromIndo"]
    
    df_import_agg = df_import.groupby("PartnerName")["TradeValue in 1000 USD"].sum().reset_index()
    df_import_agg.columns = ["Country", "TotalImport"]
    
    return df_export_agg, df_import_agg

df_export_agg, df_import_agg = aggregate_trade_data(df_export, df_import)

# ---------- 4. Merge & Feature Engineering ----------
df_merge = pd.merge(df_import_agg, df_export_agg, on="Country", how="left")
df_merge["ExportFromIndo"] = df_merge["ExportFromIndo"].fillna(0)
df_merge["IndoShare"] = np.where(df_merge["TotalImport"] > 0,
                                 df_merge["ExportFromIndo"] / df_merge["TotalImport"],
                                 0)
df_merge["IndoShare"] = np.minimum(df_merge["IndoShare"], 1.0)

# ---------- 5. Load GDP & Populasi dari CSV (World Bank Data Offline) ----------
@st.cache_data
def load_economic_data():
    """Load GDP and population data from World Bank CSV files"""
    gdp_df = pd.read_csv("dataset/API_GDP.csv", skiprows=4)
    pop_df = pd.read_csv("dataset/API_POPUL.csv", skiprows=4)
    
    # Find last valid year
    valid_years = [col for col in gdp_df.columns if col.isdigit()]
    last_year = max(valid_years) if valid_years else gdp_df.columns[-1]
    
    # Clean GDP data
    gdp_df = gdp_df[["Country Name", last_year]].rename(
        columns={"Country Name": "Country", last_year: "GDP"}
    )
    
    # Clean Population data
    pop_df = pop_df[["Country Name", last_year]].rename(
        columns={"Country Name": "Country", last_year: "Population"}
    )
    
    # Merge GDP + Population
    gdp_pop = pd.merge(gdp_df, pop_df, on="Country", how="outer")
    
    return gdp_pop, last_year

gdp_pop, last_year = load_economic_data()

# Display sample data
st.subheader(f"Contoh Data GDP & Populasi (World Bank) - Tahun {last_year}")
col1, col2 = st.columns(2)

with col1:
    st.write("**GDP (USD)**")
    st.dataframe(gdp_pop[["Country", "GDP"]].head(20))

with col2:
    st.write("**Populasi (jiwa)**")
    st.dataframe(gdp_pop[["Country", "Population"]].head(20))

# Merge economic data to main dataset
df_merge = pd.merge(df_merge, gdp_pop, on="Country", how="left")

# Fill NaN values with 0
df_merge["GDP"] = df_merge["GDP"].fillna(0)
df_merge["Population"] = df_merge["Population"].fillna(0)

# Calculate GDP per capita
df_merge["GDP_per_capita"] = np.where(
    df_merge["Population"] > 0,
    df_merge["GDP"] / df_merge["Population"],
    0
)

# ---------- 6. Feature Preparation & Scaling (dengan Outlier Handling) ----------
st.subheader("⚙️ Data Preprocessing Options")

# Pilihan metode handling
method = st.selectbox(
    "Pilih metode outlier handling:",
    ["None", "Clip (IQR)", "Replace Median", "Log Transform"]
)

def handle_outliers_clip(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.clip(lower, upper)

def handle_outliers_median(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.apply(lambda x: series.median() if x < lower or x > upper else x)

# Terapkan metode yang dipilih
for col in ["TotalImport", "GDP", "Population", "GDP_per_capita", "ExportFromIndo"]:
    if method == "Clip (IQR)":
        df_merge[col] = handle_outliers_clip(df_merge[col])
    elif method == "Replace Median":
        df_merge[col] = handle_outliers_median(df_merge[col])
    elif method == "Log Transform":
        df_merge[col] = np.log1p(df_merge[col])  # log(1+x) biar aman dari nol

# Feature set
features = ["TotalImport", "GDP", "Population", "GDP_per_capita"]
X = df_merge[features].values.astype(float)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
y = df_merge["ExportFromIndo"].values.astype(float)


from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

@st.cache_data
def train_model(X, y, hs_code):
    """
    Random Forest dengan GridSearchCV + K-Fold.
    Hasil dicache per HS code.
    """
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    param_grid = {
        "n_estimators": [100, 300],
        "max_depth": [5, 10, 15],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [2, 5],
        "max_features": ["sqrt", "log2"]
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
        verbose=0
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # Evaluasi
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    mae_train = mean_absolute_error(y_train, y_train_pred)
    mae_test = mean_absolute_error(y_test, y_test_pred)

    # Fit full model untuk prediksi keseluruhan
    model_full = RandomForestRegressor(**grid.best_params_, random_state=42)
    model_full.fit(X, y)

    best_params = grid.best_params_
    return model_full, best_params, mae_train, mae_test, r2_train, r2_test

# ---------- 7 & 8. Train Model (with Caching) ----------
model, best_params, mae_train, mae_test, r2_train, r2_test = train_model(X_scaled, y, hs)


# Display best parameters
# st.subheader("Parameter Model Terbaik")
# st.json(best_params)

# ---------- 9. Predict & Ranking ----------
y_pred = model.predict(X_scaled)
df_merge["PredictedExport"] = y_pred
df_merge["ExportGap"] = df_merge["PredictedExport"] - df_merge["ExportFromIndo"]

# Calculate feature importance
# Calculate feature importance (pakai koefisien untuk Linear Regression)
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)


# Display feature importance
st.subheader("Tingkat Kepentingan Fitur dalam Model")
fig_importance = px.bar(
    feature_importance, 
    x='importance', 
    y='feature', 
    orientation='h',
    title="Feature Importance dalam Prediksi Ekspor",
    labels={'importance': 'Tingkat Kepentingan', 'feature': 'Fitur'}
)
fig_importance.update_layout(yaxis={'categoryorder': 'total ascending'})
st.plotly_chart(fig_importance, use_container_width=True)

# Normalize predicted export for visualization
min_p, max_p = df_merge["PredictedExport"].min(), df_merge["PredictedExport"].max()
df_merge["NormalizedPredictedExport"] = np.where(max_p - min_p > 0,
    (df_merge["PredictedExport"] - min_p) / (max_p - min_p), 0.0)

df_potensial = df_merge[df_merge["ExportGap"] > 0].sort_values("ExportGap", ascending=False)
# Display top 10 potential countries
st.subheader("Detail Data Top 10 Peluang Ekspor Terbesar")
df_detail_display = df_potensial[["Country", "TotalImport", "GDP", "Population",
                                  "ExportFromIndo", "PredictedExport", "ExportGap"]].head(10)

df_detail_display.index = range(1, len(df_detail_display) + 1)

st.dataframe(
    df_detail_display,
    column_config={
        "Country": "Negara",
        "TotalImport": st.column_config.NumberColumn("Total Impor (ribu USD)", format="%d"),
        "GDP": st.column_config.NumberColumn("GDP (USD)", format="$ %d"),
        "Population": st.column_config.NumberColumn("Populasi", format="%d"),
        "ExportFromIndo": st.column_config.NumberColumn("Ekspor Aktual (ribu USD)", format="%d"),
        "PredictedExport": st.column_config.NumberColumn("Prediksi Ekspor (ribu USD)", format="%d"),
        "ExportGap": st.column_config.NumberColumn("Peluang Ekspor (ribu USD)", format="%d"),
    },
    use_container_width=True
)

# ---------- 10. Evaluasi ----------
st.subheader("Evaluasi Kinerja Model")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Test MAE", f"{mae_test:,.2f} (ribu USD)")
with col2:
    st.metric("Training R²", f"{r2_train:.4f}")
with col3:
    st.metric("Training MAE", f"{mae_train:,.2f} (ribu USD)")
with col4:
    st.metric("testing r2", f"{r2_test:.4f}")
st.markdown(f"""
**Penjelasan Metrik:**
- **Cross-Validation MAE**: Estimasi error rata-rata prediksi model pada data baru (semakin rendah semakin baik)
- **Training R²**: Seberapa baik model cocok dengan data training (0-1, semakin tinggi semakin baik)
- **Training MAE**: Error rata-rata pada data yang digunakan untuk melatih model
""")

# ---------- 11. Load GeoJSON ----------
@st.cache_data
def load_geojson():
    """Load countries GeoJSON file"""
    try:
        with open("custom.geo.json", encoding="utf-8") as f:
            countries_geojson = json.load(f)
        return countries_geojson
    except FileNotFoundError:
        st.error("File 'custom.geo.json' tidak ditemukan. Pastikan file tersebut ada di folder yang sama dengan main.py untuk menampilkan peta.")
        return None

countries_geojson = load_geojson()

if countries_geojson is not None:
    # ---------- 12. Improved Map Visualization ----------
    st.subheader("Peta Visualisasi Peluang & Kinerja Ekspor")
    
    # Create tabs for different map views
    tab1, tab2, tab3 = st.tabs(["Peluang Ekspor (Export Gap)", "Prediksi Ekspor", "Ekspor Aktual vs Prediksi"])
    
    # Harmonize country names
    df_merge["Country_for_map"] = df_merge["Country"].replace(COUNTRY_MAPPING)
    valid_admin = {f["properties"]["admin"] for f in countries_geojson["features"]}
    df_map = df_merge[df_merge["Country_for_map"].isin(valid_admin)].copy()
    
    # Aggregate data for countries that might have multiple entries
    agg_cols = {
        "TotalImport": "sum",
        "ExportFromIndo": "sum",
        "PredictedExport": "sum",
        "GDP": "sum",
        "Population": "sum",
        "ExportGap": "sum"  # This will be recalculated after aggregation
    }
    df_map = df_map.groupby("Country_for_map", as_index=False).agg(agg_cols)
    
    # Recalculate ExportGap after aggregation
    df_map["ExportGap"] = df_map["PredictedExport"] - df_map["ExportFromIndo"]
    
    # Convert to full USD values for tooltips
    for c in ["TotalImport", "ExportFromIndo", "PredictedExport", "ExportGap"]:
        df_map[c] = (df_map[c] * 1000).round(0)
    
    with tab1:
        st.markdown("""
        **Peta Peluang Ekspor** - Menampilkan semua negara berdasarkan Export Gap:
        - **Hijau/Kuning**: Peluang ekspor besar (gap positif) - target utama untuk pengembangan
        - **Biru/Ungu**: Gap negatif - Indonesia sudah ekspor lebih dari prediksi (pasar matang)
        """)
        
        # Export Gap Map (shows all countries)
        fig_gap = px.choropleth(
            df_map,
            geojson=countries_geojson,
            locations="Country_for_map",
            featureidkey="properties.admin",
            color="ExportGap",
            custom_data=["TotalImport", "ExportFromIndo", "PredictedExport", "ExportGap", "GDP"],
            hover_name="Country_for_map",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title="Peta Peluang Ekspor (Export Gap)",
            labels={"ExportGap": "Export Gap (USD)"},
        )
        
        fig_gap.update_traces(
            hovertemplate="<b>%{hovertext}</b><br>" +
                          "Total Impor: $%{customdata[0]:,}<br>" +
                          "Ekspor Aktual: $%{customdata[1]:,}<br>" +
                          "Prediksi Ekspor: $%{customdata[2]:,}<br>" +
                          "<b>Export Gap: $%{customdata[3]:,}</b><br>" +
                          "GDP: $%{customdata[4]:,}<extra></extra>"
        )
        
        fig_gap.update_geos(projection_type="natural earth", showcountries=True,
                            oceancolor="LightBlue", showocean=True)
        fig_gap.update_layout(
            margin={"r":0,"t":40,"l":0,"b":0},
            title_x=0.5,
            coloraxis_colorbar=dict(
                title="Export Gap (USD)",
                tickprefix="$",
                tickformat=",.0f"
            ),
        )
        
        st.plotly_chart(fig_gap, use_container_width=True)
        
        # Summary statistics for export gap
        col1, col2, col3 = st.columns(3)
        with col1:
            positive_gap_countries = len(df_map[df_map["ExportGap"] > 0])
            st.metric("Negara dengan Peluang Positif", positive_gap_countries)
        with col2:
            total_positive_gap = df_map[df_map["ExportGap"] > 0]["ExportGap"].sum()
            st.metric("Total Peluang Positif", f"${total_positive_gap:,.0f}")
        with col3:
            negative_gap_countries = len(df_map[df_map["ExportGap"] < 0])
            st.metric("Pasar Matang (Gap Negatif)", negative_gap_countries)
    
    with tab2:
        st.markdown("**Peta Prediksi Ekspor** - Menampilkan potensi ekspor yang diprediksi model untuk setiap negara.")
        
        # Only show countries with positive predictions
        df_map_pred = df_map[df_map["PredictedExport"] > 0]
        
        fig_pred = px.choropleth(
            df_map_pred,
            geojson=countries_geojson,
            locations="Country_for_map",
            featureidkey="properties.admin",
            color="PredictedExport",
            custom_data=["TotalImport", "ExportFromIndo", "PredictedExport", "ExportGap", "GDP"],
            hover_name="Country_for_map",
            color_continuous_scale="Viridis",
            title="Peta Prediksi Ekspor",
            labels={"PredictedExport": "Prediksi Ekspor (USD)"},
        )
        
        fig_pred.update_traces(
            hovertemplate="<b>%{hovertext}</b><br>" +
                          "Total Impor: $%{customdata[0]:,}<br>" +
                          "Ekspor Aktual: $%{customdata[1]:,}<br>" +
                          "<b>Prediksi Ekspor: $%{customdata[2]:,}</b><br>" +
                          "Export Gap: $%{customdata[3]:,}<br>" +
                          "GDP: $%{customdata[4]:,}<extra></extra>"
        )
        
        fig_pred.update_geos(projection_type="natural earth", showcountries=True,
                             oceancolor="LightBlue", showocean=True)
        fig_pred.update_layout(
            margin={"r":0,"t":40,"l":0,"b":0},
            title_x=0.5,
            coloraxis_colorbar=dict(
                title="Prediksi Ekspor (USD)",
                tickprefix="$",
                tickformat=",.0f"
            ),
        )
        
        st.plotly_chart(fig_pred, use_container_width=True)
    
    with tab3:
        st.markdown("**Perbandingan Ekspor Aktual vs Prediksi** - Analisis kinerja ekspor saat ini dibanding potensi.")
        
        # Create scatter plot comparing actual vs predicted
        fig_scatter = px.scatter(
            df_map,
            x="ExportFromIndo",
            y="PredictedExport",
            size="TotalImport",
            color="ExportGap",
            hover_name="Country_for_map",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title="Ekspor Aktual vs Prediksi Model",
            labels={
                "ExportFromIndo": "Ekspor Aktual (USD)",
                "PredictedExport": "Prediksi Ekspor (USD)",
                "TotalImport": "Total Impor (USD)",
                "ExportGap": "Export Gap (USD)"
            }
        )
        
        # Add diagonal line for reference (where actual = predicted)
        min_val = min(df_map["ExportFromIndo"].min(), df_map["PredictedExport"].min())
        max_val = max(df_map["ExportFromIndo"].max(), df_map["PredictedExport"].max())
        fig_scatter.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Ekspor Aktual = Prediksi",
                line=dict(dash="dash", color="red")
            )
        )
        
        fig_scatter.update_layout(
            xaxis_title="Ekspor Aktual (USD)",
            yaxis_title="Prediksi Ekspor (USD)",
            title_x=0.5
        )
        
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        st.markdown("""
        **Interpretasi Scatter Plot:**
        - **Di atas garis merah**: Negara dengan potensi ekspor lebih besar dari aktual (peluang)
        - **Di bawah garis merah**: Negara dimana Indonesia sudah ekspor melebihi prediksi (pasar matang)
        - **Ukuran lingkaran**: Besarnya total impor negara tersebut (ukuran pasar)
        """)

# ---------- 13. Bar Chart with Fixed Parameter ----------
st.subheader("Top 10 Negara Berdasarkan Prediksi Ekspor")
fig_bar = px.bar(
    df_potensial.head(10), 
    x="Country", 
    y="NormalizedPredictedExport",
    title="Top 10 Negara Potensial untuk Ekspor (Normalisasi Prediksi)",
    labels={
        "Country": "Negara",
        "NormalizedPredictedExport": "Prediksi Ekspor (Dinormalisasi)"
    }
)
fig_bar.update_layout(xaxis_tickangle=-45)
st.plotly_chart(fig_bar, use_container_width=True)

# ---------- 14. Enhanced Insights Section ----------
st.subheader("- Insights & Analisis Mendalam")

# Calculate key insights
top_opportunities = df_merge[df_merge["ExportGap"] > 0].nlargest(5, "ExportGap")
mature_markets = df_merge[df_merge["ExportGap"] < 0].nsmallest(5, "ExportGap")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Peluang Terbesar")
    for idx, (_, row) in enumerate(top_opportunities.iterrows(), 1):
        gap_usd = row["ExportGap"] * 1000
        st.markdown(f"**{idx}. {row['Country']}**")
        st.markdown(f"   Peluang: ${gap_usd:,.0f}")
        st.markdown(f"   GDP per Kapita: ${row['GDP_per_capita']:,.0f}")

with col2:
    st.markdown("### Pasar Matang")
    for idx, (_, row) in enumerate(mature_markets.iterrows(), 1):
        gap_usd = abs(row["ExportGap"]) * 1000
        st.markdown(f"**{idx}. {row['Country']}**")
        st.markdown(f"   Over-performance: ${gap_usd:,.0f}")
        st.markdown(f"   Share: {row['IndoShare']*100:.1f}%")

# ---------- 15. Kesimpulan & Rekomendasi ----------
st.subheader("Kesimpulan & Rekomendasi")

st.markdown(f"""
### Metodologi
Analisis ini menggunakan model *machine learning* **Random Forest Regressor** untuk memprediksi potensi nilai ekspor Indonesia untuk produk dengan HS Code **{hs:02d}**. Model ini dilatih berdasarkan beberapa faktor ekonomi utama dari setiap negara tujuan, yaitu:
- **Total Impor Negara Tujuan**: Seberapa besar pasar impor negara tersebut untuk produk terkait.
- **PDB (GDP)**: Ukuran kekuatan ekonomi negara tujuan.
- **Populasi**: Ukuran pasar konsumen.
- **PDB per Kapita**: Indikator daya beli masyarakat.

Angka-angka yang ditampilkan berasal dari prediksi model ini. Potensi sebuah negara diukur melalui **"Export Gap"**, yaitu selisih antara nilai ekspor yang diprediksi oleh model (potensi pasar) dengan nilai ekspor aktual Indonesia ke negara tersebut.

### Rekomendasi Strategis

**🎯 Fokus Pengembangan Pasar Baru:**
Prioritaskan negara-negara dengan Export Gap positif terbesar yang memiliki:
- Stabilitas ekonomi dan politik yang baik
- Kemudahan akses logistik
- Regulasi perdagangan yang mendukung

**✅ Pertahankan Pasar Matang:**
Untuk negara dengan Export Gap negatif, fokus pada:
- Diversifikasi produk dalam HS Code yang sama
- Peningkatan nilai tambah produk
- Memperkuat posisi kompetitif

**📊 Monitoring Berkelanjutan:**
- Pantau perubahan kondisi ekonomi negara target
- Evaluasi kinerja prediksi model secara berkala
- Sesuaikan strategi berdasarkan tren pasar global
""")

# Display recommendation table
df_rekomendasi = df_potensial[['Country', 'PredictedExport', 'ExportFromIndo', 'ExportGap']].head(10).copy()
df_rekomendasi.columns = ['Negara', 'Potensi Ekspor', 'Ekspor Aktual', 'Peluang (Export Gap)']

# Convert to full USD
df_rekomendasi['Potensi Ekspor'] = df_rekomendasi['Potensi Ekspor'] * 1000
df_rekomendasi['Ekspor Aktual'] = df_rekomendasi['Ekspor Aktual'] * 1000
df_rekomendasi['Peluang (Export Gap)'] = df_rekomendasi['Peluang (Export Gap)'] * 1000

# Format currency with scientific notation
def format_currency_scientific(x):
    return f"${x:,.0f} ({x:.2e})"

for col in ['Potensi Ekspor', 'Ekspor Aktual', 'Peluang (Export Gap)']:
    df_rekomendasi[col] = df_rekomendasi[col].apply(format_currency_scientific)

df_rekomendasi.index = np.arange(1, len(df_rekomendasi) + 1)

st.subheader("📋 Tabel Rekomendasi Negara Target")
st.dataframe(df_rekomendasi, use_container_width=True)

st.markdown("""
---
**Disclaimer**: Hasil ini hanya sebagai referensi awal yang dihasilkan oleh model prediktif. Angka prediksi merupakan estimasi berdasarkan data historis dan tidak menjamin kinerja di masa depan. Disarankan untuk melakukan analisis pasar yang lebih mendalam dan berkonsultasi dengan ahli perdagangan internasional sebelum mengambil keputusan strategis.
""")

# Footer
st.markdown("---", unsafe_allow_html=True)

# # Custom CSS for footer with Kemendag background (cleaned)
footer_css = """
<style>
    .footer-hero {
      position: relative;
      width: 100%;
      height: 360px;
      margin-top: 30px;
      overflow: hidden;
      border-radius: 16px;
      font-family: 'Segoe UI', sans-serif;
    }
    .footer-hero::before {
      content: "";
      background: url('https://satudata.kemendag.go.id/depan/images/bg-hero2.jpg') center center / cover no-repeat;
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      z-index: 0;
      opacity: 0.5;
    }
    .footer-hero video {
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      object-fit: cover;
      z-index: 0;
      opacity: 0.4;
      transition: opacity 0.5s ease-in-out;
    }
    .footer-hero-content {
      position: relative;
      z-index: 1;
      padding: 40px 20px;
      color: white;
      text-align: center;
    }
    .footer-hero-content h1 {
      font-size: 28px;
      font-weight: bold;
      margin-bottom: 8px;
      color: #fff;
      text-shadow: 1px 1px 3px rgba(0,0,0,0.6);
    }
    .footer-hero-content p {
      font-size: 16px;
      color: #e0e0e0;
    }
    .footer-hero .social-icons img {
      width: 36px;
      margin: 10px 8px 0;
      filter: drop-shadow(0 0 2px white);
      transition: transform 0.2s ease;
    }
    .footer-hero .social-icons img:hover {
      transform: scale(1.2);
    }

    .footer-hero .main-logo {
    max-width: 280px;  
    height: auto;
    margin-top: 12px;
}

</style>
"""
st.markdown(footer_css, unsafe_allow_html=True)

footer_html = """
<div class="footer-hero">
  <video autoplay muted loop playsinline>
    <source src="https://satudata.kemendag.go.id/depan/video/beranda-hero.webm" type="video/webm">
  </video>
  <div class="footer-hero-content">
    <h1>#AyoDagang</h1>
    <div class="custom-footer">
      <a href="https://satudata.kemendag.go.id/">
        <img src="https://satudata.kemendag.go.id/brand/logo/footer-light.svg" class="main-logo" alt="Satu Data Affiliated Logo">
      </a>
      <br>
      <br>
      <p>Jl. M. I. Ridwan Rais No. 5, Gambir, Kecamatan Gambir, Kota Jakarta Pusat, 
         Daerah Khusus Ibukota Jakarta 10110, Indonesia</p>
      <p>Created by <b>Afebrio</b> - Kementerian Perdagangan RI</p>
      <div class="social-icons">
        <a href="https://instagram.com/afebrioo" target="_blank">
          <img src="https://img.icons8.com/ios-filled/50/ffffff/instagram-new.png" alt="Instagram"/>
        </a>
        <a href="https://www.linkedin.com/in/afebrioo/" target="_blank">
          <img src="https://img.icons8.com/ios-filled/50/ffffff/linkedin.png" alt="LinkedIn"/>
        </a>
        <a href="https://github.com/afebrioo" target="_blank">
          <img src="https://img.icons8.com/ios-filled/50/ffffff/github.png" alt="GitHub"/>
        </a>
      </div>
    </div>
  </div>
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
