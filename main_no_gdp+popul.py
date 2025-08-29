import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split, KFold
import warnings
import plotly.express as px
import plotly.graph_objects as go
import json
import logging
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
from pathlib import Path
from country_mapping import COUNTRY_MAPPING

# Suppress warnings
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
@dataclass
class Config:
    """Application configuration"""
    MODEL_PARAMS = {
        'test_size': 0.2,
        'random_state': 42,
        'cv_folds': 5,
        'n_jobs': -1
    }
    
    PARAM_GRID = {
        "n_estimators": [100, 300],
        "max_depth": [5, 10, 15],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [2, 5],
        "max_features": ["sqrt", "log2"]
    }
    
    VISUALIZATION = {
        'color_scales': {
            'export_gap': 'RdYlGn',
            'potential': 'Viridis'
        },
        'top_countries': 10
    }
    
    REQUIRED_COLUMNS = {
        'export': ['ReporterCode', 'PartnerName', 'TradeValue in 1000 USD', 'Year'],
        'import': ['ReporterCode', 'PartnerName', 'TradeValue in 1000 USD', 'Year']
    }

config = Config()

class DataProcessor:
    """Handle data loading and preprocessing"""
    
    @staticmethod
    @st.cache_data
    def load_hscode_data() -> Optional[pd.DataFrame]:
        """Load and process HS code dataset"""
        try:
            if not Path("dataset/wits.csv").exists():
                st.error("HS Code dataset file not found: dataset/wits.csv")
                return None
                
            hscode_dataset = pd.read_csv("dataset/wits.csv")
            hscode_dataset.columns = ['raw']
            
            # Filter out Total entries
            hscode_dataset = hscode_dataset[
                ~hscode_dataset['raw'].str.contains("Total", case=False, na=False)
            ]
            
            # Split product code and name
            split_data = hscode_dataset['raw'].str.split(' -- ', expand=True)
            if split_data.shape[1] < 2:
                st.error("Invalid format in HS Code dataset")
                return None
                
            hscode_dataset[['ProductCode', 'ProductName']] = split_data
            hscode_dataset = hscode_dataset.dropna(subset=['ProductCode', 'ProductName']).reset_index(drop=True)
            hscode_dataset['ProductName'] = hscode_dataset['ProductName'].str.lower()
            
            logger.info(f"Loaded {len(hscode_dataset)} HS codes")
            return hscode_dataset
            
        except Exception as e:
            st.error(f"Error loading HS code data: {str(e)}")
            logger.error(f"Error loading HS code data: {e}")
            return None
    
    @staticmethod
    def get_file_mapping() -> Dict[int, Tuple[str, str]]:
        """Get file mapping for different HS codes"""
        return {
            1: ("dataset/hs01.csv", "dataset/hs01import.csv"),
            2: ("dataset/hs02.csv", "dataset/hs02import.csv"),
            3: ("dataset/hs3.csv", "dataset/hs03import.csv"),
            4: ("dataset/hs04.csv", "dataset/hs04import.csv"),
            5: ("dataset/hs05.csv", "dataset/hs05import.csv"),
        }
    
    @staticmethod
    @st.cache_data
    def load_trade_data(hs_code: int) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Load and validate trade data"""
        try:
            file_map = DataProcessor.get_file_mapping()
            
            if hs_code not in file_map:
                st.error(f"HS Code {hs_code} is not supported")
                return None, None
            
            export_file, import_file = file_map[hs_code]
            
            # Check if files exist
            if not Path(export_file).exists():
                st.error(f"Export data file not found: {export_file}")
                return None, None
                
            if not Path(import_file).exists():
                st.error(f"Import data file not found: {import_file}")
                return None, None
            
            # Load data
            df_export = pd.read_csv(export_file, dtype={"ProductCode": str})
            df_import = pd.read_csv(import_file, dtype={"ProductCode": str})
            
            # Validate data structure
            validation_errors = DataProcessor.validate_data_structure(df_export, df_import)
            if validation_errors:
                for error in validation_errors:
                    st.error(error)
                return None, None
            
            # Filter and clean data
            df_export = DataProcessor.filter_export_data(df_export)
            df_import = DataProcessor.filter_import_data(df_import)
            
            logger.info(f"Loaded trade data for HS{hs_code:02d}: {len(df_export)} export, {len(df_import)} import records")
            return df_export, df_import
            
        except Exception as e:
            st.error(f"Error loading trade data: {str(e)}")
            logger.error(f"Error loading trade data for HS{hs_code}: {e}")
            return None, None
    
    @staticmethod
    def validate_data_structure(df_export: pd.DataFrame, df_import: pd.DataFrame) -> list:
        """Validate data structure and required columns"""
        errors = []
        
        # Check export data
        missing_export_cols = set(config.REQUIRED_COLUMNS['export']) - set(df_export.columns)
        if missing_export_cols:
            errors.append(f"Missing columns in export data: {missing_export_cols}")
        
        # Check import data
        missing_import_cols = set(config.REQUIRED_COLUMNS['import']) - set(df_import.columns)
        if missing_import_cols:
            errors.append(f"Missing columns in import data: {missing_import_cols}")
        
        # Check if data is empty
        if df_export.empty:
            errors.append("Export data is empty")
        
        if df_import.empty:
            errors.append("Import data is empty")
        
        return errors
    
    @staticmethod
    def filter_export_data(df: pd.DataFrame) -> pd.DataFrame:
        """Filter and clean export data"""
        df_filtered = df[
            (df["ReporterCode"] == 360) & 
            (df["PartnerName"] != "World")
        ].copy()
        
        df_filtered["Year"] = df_filtered["Year"].astype(str).str.replace(",", "").astype(int)
        return df_filtered
    
    @staticmethod
    def filter_import_data(df: pd.DataFrame) -> pd.DataFrame:
        """Filter and clean import data"""
        df_filtered = df[
            (df["ReporterCode"] != 360) & 
            (df["PartnerName"] != "World")
        ].copy()
        
        df_filtered["Year"] = df_filtered["Year"].astype(str).str.replace(",", "").astype(int)
        return df_filtered

class OutlierHandler:
    """Handle different outlier treatment methods"""
    
    @staticmethod
    def handle_outliers_clip(series: pd.Series) -> pd.Series:
        """Clip outliers using IQR method"""
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return series.clip(lower, upper)
    
    @staticmethod
    def handle_outliers_median(series: pd.Series) -> pd.Series:
        """Replace outliers with median"""
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        median_val = series.median()
        return series.apply(lambda x: median_val if x < lower or x > upper else x)
    
    @staticmethod
    def apply_log_transform(series: pd.Series) -> pd.Series:
        """Apply log transformation"""
        return np.log1p(series)
    
    @classmethod
    def apply_method(cls, df: pd.DataFrame, method: str, columns: list) -> pd.DataFrame:
        """Apply outlier handling method to specified columns"""
        df_processed = df.copy()
        
        for col in columns:
            if method == "Clip (IQR)":
                df_processed[col] = cls.handle_outliers_clip(df_processed[col])
            elif method == "Replace Median":
                df_processed[col] = cls.handle_outliers_median(df_processed[col])
            elif method == "Log Transform":
                df_processed[col] = cls.apply_log_transform(df_processed[col])
        
        return df_processed

class ModelTrainer:
    """Handle model training and evaluation"""
    
    @staticmethod
    @st.cache_data
    def train_model(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train Random Forest model with hyperparameter tuning"""
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=config.MODEL_PARAMS['test_size'], 
                random_state=config.MODEL_PARAMS['random_state']
            )
            
            # Cross-validation setup
            cv = KFold(
                n_splits=config.MODEL_PARAMS['cv_folds'], 
                shuffle=True, 
                random_state=config.MODEL_PARAMS['random_state']
            )
            
            # Grid search
            with st.spinner("Training model with hyperparameter optimization..."):
                grid = GridSearchCV(
                    RandomForestRegressor(random_state=config.MODEL_PARAMS['random_state']),
                    param_grid=config.PARAM_GRID,
                    cv=cv,
                    scoring="r2",
                    n_jobs=config.MODEL_PARAMS['n_jobs']
                )
                grid.fit(X_train, y_train)
            
            # Get best model
            best_model = grid.best_estimator_
            
            # Predictions
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)
            
            # Metrics
            metrics = {
                'r2_train': r2_score(y_train, y_train_pred),
                'r2_test': r2_score(y_test, y_test_pred),
                'mae_train': mean_absolute_error(y_train, y_train_pred),
                'mae_test': mean_absolute_error(y_test, y_test_pred)
            }
            
            # Train final model on full dataset
            model_full = RandomForestRegressor(
                **grid.best_params_, 
                random_state=config.MODEL_PARAMS['random_state']
            )
            model_full.fit(X, y)
            
            logger.info(f"Model training completed. Test R²: {metrics['r2_test']:.4f}")
            
            return {
                'model': model_full,
                'best_params': grid.best_params_,
                'metrics': metrics,
                'feature_importance': best_model.feature_importances_
            }
            
        except Exception as e:
            st.error(f"Error during model training: {str(e)}")
            logger.error(f"Model training failed: {e}")
            return None

class Visualizer:
    """Handle all visualizations"""
    
    @staticmethod
    @st.cache_data
    def load_geojson() -> Optional[dict]:
        """Load GeoJSON data for maps"""
        try:
            geojson_path = Path("custom.geo.json")
            if not geojson_path.exists():
                st.warning("GeoJSON file not found. Map visualizations will be disabled.")
                return None
                
            with open(geojson_path, encoding="utf-8") as f:
                geojson_data = json.load(f)
                
            logger.info("GeoJSON data loaded successfully")
            return geojson_data
            
        except Exception as e:
            st.error(f"Error loading GeoJSON: {str(e)}")
            logger.error(f"Error loading GeoJSON: {e}")
            return None
    
    @staticmethod
    def create_choropleth_map(df: pd.DataFrame, geojson: dict, 
                            color_col: str, title: str, 
                            color_scale: str = "Viridis") -> go.Figure:
        """Create choropleth map"""
        fig = px.choropleth(
            df,
            geojson=geojson,
            locations="Country_for_map",
            featureidkey="properties.admin",
            color=color_col,
            custom_data=["TotalImport", "ExportFromIndo", "PredictedExport", "SelisihEkspor"],
            hover_name="Country_for_map",
            color_continuous_scale=color_scale,
            color_continuous_midpoint=0 if color_scale == "RdYlGn" else None,
            title=title,
            labels={color_col: title}
        )
        
        fig.update_traces(
            hovertemplate="<b>%{hovertext}</b><br>" +
                          "Total Impor: $%{customdata[0]:,}<br>" +
                          "Ekspor Aktual: $%{customdata[1]:,}<br>" +
                          "Potensi Ekspor: $%{customdata[2]:,}<br>" +
                          "<b>Selisih Ekspor: $%{customdata[3]:,}</b><extra></extra>"
        )
        
        fig.update_geos(projection_type="natural earth", showcountries=True)
        return fig
    
    @staticmethod
    def create_scatter_plot(df: pd.DataFrame) -> go.Figure:
        """Create actual vs potential export scatter plot"""
        fig = px.scatter(
            df,
            x="ExportFromIndo",
            y="PredictedExport",
            size="TotalImport",
            color="SelisihEkspor",
            hover_name="Country_for_map",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title="Ekspor Aktual vs Potensi",
            labels={
                "ExportFromIndo": "Ekspor Aktual (USD)",
                "PredictedExport": "Potensi Ekspor (USD)"
            }
        )
        
        # Add diagonal line
        min_val = min(df["ExportFromIndo"].min(), df["PredictedExport"].min())
        max_val = max(df["ExportFromIndo"].max(), df["PredictedExport"].max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Aktual = Potensi",
                line=dict(dash="dash", color="red")
            )
        )
        return fig

    
    @staticmethod
    def create_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, 
                        title: str, n_top: int = 10) -> go.Figure:
        """Create bar chart for top countries"""
        df_top = df.head(n_top)
        
        fig = px.bar(
            df_top,
            x=x_col,
            y=y_col,
            title=title,
            labels={x_col: "Negara", y_col: "Potensi Ekspor (ribu USD)"}
        )
        
        fig.update_layout(xaxis_tickangle=-45)
        return fig

def main():
    """Main application function"""
    st.set_page_config(
        page_title="Analisis Ekspor Indonesia", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 Analisis Peluang Ekspor Indonesia")
    st.markdown("---")
    
    # Initialize data processor
    data_processor = DataProcessor()
    
    # Load HS Code data
    with st.spinner("Loading HS Code data..."):
        hscode_dataset = data_processor.load_hscode_data()
    
    if hscode_dataset is None:
        st.stop()
    
    # Display HS Code sample
    st.subheader("🔍 Daftar Sample HS Code")
    st.dataframe(hscode_dataset[['ProductCode', 'ProductName']].head(1000))
    
    # HS Code selection
    st.subheader("⚙️ Konfigurasi Analisis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        hs = st.selectbox(
            f"Pilih HS Code (01-05):", 
            ["01", "02", "03", "04", "05"], 
            index=0,
            help="Pilih kode HS untuk analisis ekspor"
        )
        hs = int(hs)
    
    with col2:
        method = st.selectbox(
            "Pilih metode outlier handling:",
            ["None", "Clip (IQR)", "Replace Median", "Log Transform"],
            help="Metode untuk menangani data outlier"
        )
    
    # Load trade data
    with st.spinner("Loading trade data..."):
        df_export, df_import = data_processor.load_trade_data(hs)
    
    if df_export is None or df_import is None:
        st.stop()
    
    # Display sample data
    st.subheader("📊 Sample Data Ekspor")
    st.dataframe(df_export.head(), use_container_width=True)
    
    # Data aggregation
    with st.spinner("Processing data..."):
        # Aggregate data
        df_export_agg = df_export.groupby("PartnerName")["TradeValue in 1000 USD"].sum().reset_index()
        df_export_agg.columns = ["Country", "ExportFromIndo"]
        
        df_import_agg = df_import.groupby("PartnerName")["TradeValue in 1000 USD"].sum().reset_index()
        df_import_agg.columns = ["Country", "TotalImport"]
        
        # Merge data
        df_merge = pd.merge(df_import_agg, df_export_agg, on="Country", how="left")
        df_merge["ExportFromIndo"] = df_merge["ExportFromIndo"].fillna(0)
        df_merge["IndoShare"] = np.where(
            df_merge["TotalImport"] > 0,
            df_merge["ExportFromIndo"] / df_merge["TotalImport"],
            0
        )
        df_merge["IndoShare"] = np.minimum(df_merge["IndoShare"], 1.0)
        
        # Apply outlier handling
        if method != "None":
            columns_to_process = ["TotalImport", "ExportFromIndo", "IndoShare"]
            df_merge = OutlierHandler.apply_method(df_merge, method, columns_to_process)
    
    # Feature preparation and model training
    features = ["TotalImport"]
    X = df_merge[features].values.astype(float)
    y = df_merge["ExportFromIndo"].values.astype(float)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model_results = ModelTrainer.train_model(X_scaled, y)
    
    if model_results is None:
        st.error("Model training failed. Please check your data and try again.")
        st.stop()
    
    # Make predictions
    df_merge["PredictedExport"] = model_results['model'].predict(X_scaled)
    df_merge["SelisihEkspor"] = (df_merge["PredictedExport"] - df_merge["ExportFromIndo"]).clip(lower=0)
    
    # Get potential countries
    df_potensial = df_merge[df_merge["SelisihEkspor"] > 0].sort_values("SelisihEkspor", ascending=False)
    
    # Model evaluation
    st.subheader("📈 Evaluasi Kinerja Model")
    
    metrics = model_results['metrics']
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Training R²", f"{metrics['r2_train']:.4f}")
    with col2:
        st.metric("Testing R²", f"{metrics['r2_test']:.4f}")
    with col3:
        st.metric("Training MAE", f"{metrics['mae_train']:,.0f} ribu USD")
    with col4:
        st.metric("Testing MAE", f"{metrics['mae_test']:,.0f} ribu USD")
    
    # Data overview
    st.subheader("🗂️ Detail Negara Tujuan Ekspor")
    
    df_display = df_merge[[
        "Country", "TotalImport", "ExportFromIndo", "PredictedExport", "SelisihEkspor", "IndoShare"
    ]].copy()
    
    st.dataframe(
        df_display,
        column_config={
            "Country": "Negara",
            "TotalImport": st.column_config.NumberColumn("Total Impor (ribu USD)", format="%.0f"),
            "ExportFromIndo": st.column_config.NumberColumn("Ekspor Aktual (ribu USD)", format="%.0f"),
            "PredictedExport": st.column_config.NumberColumn("Potensi Ekspor (ribu USD)", format="%.0f"),
            "SelisihEkspor": st.column_config.NumberColumn("Selisih Ekspor (ribu USD)", format="%.0f"),
            "IndoShare": st.column_config.ProgressColumn(
                "Share Indonesia",
                format="%.2f",
                min_value=0.0,
                max_value=1.0
            )
        },
        use_container_width=True,
        height=400
    )
    
    # Visualizations
    visualizer = Visualizer()
    countries_geojson = visualizer.load_geojson()
    
    if countries_geojson is not None:
        st.subheader("🌍 Visualisasi Peta")
        
        # Prepare map data
        df_merge["Country_for_map"] = df_merge["Country"].replace(COUNTRY_MAPPING)
        valid_admin = {f["properties"]["admin"] for f in countries_geojson["features"]}
        df_map = df_merge[df_merge["Country_for_map"].isin(valid_admin)].copy()
        
        # Aggregate for multiple entries
        agg_cols = {
            "TotalImport": "sum",
            "ExportFromIndo": "sum", 
            "PredictedExport": "sum",
            "SelisihEkspor": "sum"
        }
        df_map = df_map.groupby("Country_for_map", as_index=False).agg(agg_cols)
        
        # Convert to USD (from thousands)
        for col in ["TotalImport", "ExportFromIndo", "PredictedExport", "SelisihEkspor"]:
            df_map[col] = (df_map[col] * 1000).round(0)
        
        # Create map tabs
        tab1, tab2, tab3 = st.tabs([
            "🎯 Peluang Ekspor", 
            "💰 Potensi Ekspor", 
            "📊 Aktual vs Potensi"
        ])
        
        with tab1:
            fig_gap = visualizer.create_choropleth_map(
                df_map, countries_geojson, "SelisihEkspor",
                "Peta Selisih Ekspor", "RdYlGn"
            )
            st.plotly_chart(fig_gap, use_container_width=True)
        
        with tab2:
            df_map_potential = df_map[df_map["PredictedExport"] > 0]
            fig_pred = visualizer.create_choropleth_map(
                df_map_potential, countries_geojson, "PredictedExport",
                "Peta Potensi Ekspor", "Viridis"
            )
            st.plotly_chart(fig_pred, use_container_width=True)
        
        with tab3:
            with st.expander("📚 Panduan Membaca Scatter Plot", expanded=False):
                st.markdown("""
                ## 🎯 Apa yang Ditunjukkan Scatter Plot Ini?
                Scatter plot ini membandingkan **ekspor aktual Indonesia (X)** dengan **potensi ekspor hasil prediksi (Y)**.
                - Bubble besar = pasar impor besar
                - Warna hijau → masih banyak peluang ekspor
                - Warna merah → kinerja sudah mendekati/melampaui potensi
                - Garis merah = posisi ideal (aktual = potensi)
                
                **Interpretasi cepat:**
                - 🟢 Kiri Atas = Target utama (potensi besar tapi ekspor masih kecil)
                - 🟡 Kanan Atas = Bagus, masih bisa dikembangkan
                - 🔴 Di atas garis = sudah over-perform
                - ⚪ Kiri Bawah = pasar kecil
                """)

            fig_scatter = visualizer.create_scatter_plot(df_map)
            st.plotly_chart(fig_scatter, use_container_width=True, key="scatter_chart")

    # Bar chart
    st.subheader("📊 Top 10 Negara Berdasarkan Potensi Ekspor")
    fig_bar = visualizer.create_bar_chart(
        df_potensial, "Country", "PredictedExport", 
        "Top 10 Negara Potensial", 10
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Insights and recommendations
    st.subheader("💡 Insights & Rekomendasi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Peluang Terbesar")
        top_opportunities = df_merge[df_merge["SelisihEkspor"] > 0].nlargest(5, "SelisihEkspor")
        
        for idx, (_, row) in enumerate(top_opportunities.iterrows(), 1):
            st.markdown(f"**{idx}. {row['Country']}**")
            st.markdown(f"   💰 Peluang: ${(row['SelisihEkspor']*1000):,.0f}")
            st.markdown(f"   📈 Share Indonesia: {row['IndoShare']*100:.1f}%")
            st.markdown("---")
    
    with col2:
        st.markdown("### 📊 Statistik Model")
        st.markdown(f"**Akurasi Model (R²):** {metrics['r2_test']:.4f}")
        st.markdown(f"**Error Rate (MAE):** ${metrics['mae_test']:,.0f}")
        st.markdown(f"**Negara dengan Peluang:** {len(df_potensial)}")
        st.markdown(f"**Total Potensi Ekspor:** ${(df_potensial['SelisihEkspor'].sum()*1000):,.0f}")
    
    # Recommendation table
    st.subheader("📋 Tabel Rekomendasi Negara Target")
    
    df_rekomendasi = df_potensial[['Country', 'PredictedExport', 'ExportFromIndo', 'SelisihEkspor']].head(10).copy()
    df_rekomendasi.columns = ['Negara', 'Potensi Ekspor', 'Ekspor Aktual', 'Selisih Ekspor']
    
    for col in ['Potensi Ekspor', 'Ekspor Aktual', 'Selisih Ekspor']:
        df_rekomendasi[col] = df_rekomendasi[col] * 1000
        df_rekomendasi[col] = df_rekomendasi[col].apply(lambda x: f"${x:,.0f}")
    
    df_rekomendasi.index = np.arange(1, len(df_rekomendasi)+1)
    st.dataframe(df_rekomendasi, use_container_width=True)
    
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


if __name__ == "__main__":
    main()