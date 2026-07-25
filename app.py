"""Streamlit application to predict the resale price of used cars."""

import streamlit as st
import pandas as pd
import numpy as np


# ==========================================
# DATA LOADING & CLEANING
# ==========================================

@st.cache_data
def load_data(file_path: str = "used_cars.csv") -> pd.DataFrame:
    """Load the used cars dataset and perform data cleaning and preprocessing."""
    # 1. Load the CSV
    df = pd.read_csv(file_path)
    
    # Print raw dtypes and sample values of key columns
    print("--- RAW DATA SPECIFICATIONS ---")
    print("Raw columns and dtypes:")
    print(df.dtypes)
    print("\nRaw sample values of milage, price, and engine:")
    print(df[['milage', 'price', 'engine']].head(5))
    print("-------------------------------\n")
    
    # 2. Clean milage: strip non-numeric characters and convert to numeric (integer miles)
    df['milage'] = df['milage'].astype(str).str.replace(r'[^\d]', '', regex=True)
    df['milage'] = pd.to_numeric(df['milage'], errors='coerce')
    milage_median = df['milage'].median()
    df['milage'] = df['milage'].fillna(milage_median)
    
    # 3. Clean price: strip non-numeric characters and convert to numeric
    df['price'] = df['price'].astype(str).str.replace(r'[^\d.]', '', regex=True)
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    price_median = df['price'].median()
    df['price'] = df['price'].fillna(price_median).astype(float)
    
    # 4. Handle model_year and derive car_age
    df['model_year'] = pd.to_numeric(df['model_year'], errors='coerce')
    year_median = df['model_year'].median()
    df['model_year'] = df['model_year'].fillna(year_median).astype(int)
    
    max_year = int(df['model_year'].max())
    baseline_year = max_year if max_year >= 2024 else 2024
    df['car_age'] = baseline_year - df['model_year']
    
    # 5. Handle missing values for categorical columns (impute with explicit "Unknown")
    categorical_cols = ['fuel_type', 'transmission', 'accident', 'clean_title']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()
            df[col] = df[col].replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
            
    # 6. Cap extreme outliers in price and milage using percentile capping (1st and 99th percentile)
    milage_p1, milage_p99 = df['milage'].quantile([0.01, 0.99])
    df['milage'] = df['milage'].clip(lower=milage_p1, upper=milage_p99).round().astype(int)
    
    price_p1, price_p99 = df['price'].quantile([0.01, 0.99])
    df['price'] = df['price'].clip(lower=price_p1, upper=price_p99)
    
    # 7. Extract numeric engine_hp (horsepower) and engine_size_l (liters) from engine text using regex
    raw_hp = df['engine'].astype(str).str.extract(r'(\d+(?:\.\d+)?)\s*[Hh][Pp]')[0].astype(float)
    hp_success_count = raw_hp.notna().sum()
    hp_median = raw_hp.median()
    df['engine_hp'] = raw_hp.fillna(hp_median)
    hp_fallback_count = len(df) - hp_success_count
    
    raw_liters = df['engine'].astype(str).str.extract(r'(\d+(?:\.\d+)?)\s*(?:[Ll]|[Ll]iter[s]?)')[0].astype(float)
    l_success_count = raw_liters.notna().sum()
    l_median = raw_liters.median()
    df['engine_size_l'] = raw_liters.fillna(l_median)
    l_fallback_count = len(df) - l_success_count
    
    print("--- ENGINE PARSING REPORT ---")
    print(f"Engine HP: {hp_success_count} rows successfully parsed, {hp_fallback_count} rows fell back to median ({hp_median:.1f} HP).")
    print(f"Engine Liters: {l_success_count} rows successfully parsed, {l_fallback_count} rows fell back to median ({l_median:.1f} L).")
    print("-----------------------------\n")
    
    # 8. Print final summary: row count, price range (min/max/median), and cleaned column dtypes
    print("--- CLEANED DATA SUMMARY ---")
    print(f"Total row count: {len(df)}")
    print(f"Price range: Min=${df['price'].min():,.2f}, Max=${df['price'].max():,.2f}, Median=${df['price'].median():,.2f}")
    print("Cleaned column dtypes:")
    print(df.dtypes)
    print("----------------------------\n")
    
    return df




# ==========================================
# FEATURE ENGINEERING & MODEL TRAINING
# ==========================================

@st.cache_resource
def train_model(df: pd.DataFrame):
    """Train an XGBoost Regressor to predict car price and return evaluation metrics, encoders, and model."""
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    # 1. Define feature set (dropping 'model' and exact colors due to high-cardinality / low-signal)
    categorical_cols = ['brand', 'fuel_type', 'transmission', 'accident', 'clean_title']
    numerical_cols = ['car_age', 'milage', 'engine_hp', 'engine_size_l']
    feature_cols = ['car_age', 'milage', 'engine_hp', 'engine_size_l', 'brand', 'fuel_type', 'transmission', 'accident', 'clean_title']
    
    # 2. Extract feature matrix X and target y
    X = df[feature_cols].copy()
    y = df['price'].copy()
    
    # 3. Encode categorical features using LabelEncoder per categorical feature
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
    
    # 4. Train / Test Split (80/20 random split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 5. Train XGBoost Regressor
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # 6. Evaluate model performance on test set
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # 7. Extract and print Feature Importances
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print("--- MODEL TRAINING & EVALUATION REPORT ---")
    print(f"Test MAE:  ${mae:,.2f}")
    print(f"Test RMSE: ${rmse:,.2f}")
    print(f"Test R²:   {r2:.4f}")
    print("\nFeature Importances:")
    print(importance_df.to_string(index=False))
    print("------------------------------------------\n")
    
    # 8. Return trained model, fitted encoders, exact feature column order, MAE, RMSE, R², and feature importances
    return model, encoders, feature_cols, mae, rmse, r2, importance_df


# ==========================================
# STREAMLIT UI
# ==========================================

def main() -> None:
    st.set_page_config(
        page_title="AutoPulse",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Custom Premium CSS for layout and aesthetics (matching RiskSphere styling)
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
            
            /* Font styles */
            html, body, [class*="css"], .stMarkdown {
                font-family: 'Outfit', sans-serif;
            }
            
            /* Header Banner styling */
            .header-container {
                background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                padding: 2.5rem;
                border-radius: 20px;
                color: white;
                margin-bottom: 2rem;
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
                position: relative;
                overflow: hidden;
            }
            .header-container::before {
                content: '';
                position: absolute;
                top: -50%;
                left: -50%;
                width: 200%;
                height: 200%;
                background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 60%);
                pointer-events: none;
            }
            .header-title {
                font-size: 2.5rem;
                font-weight: 800;
                margin-bottom: 0.5rem;
                letter-spacing: -0.5px;
            }
            .header-subtitle {
                font-size: 1.1rem;
                font-weight: 300;
                opacity: 0.9;
            }
            
            /* Input subheaders */
            .section-title {
                font-size: 1.25rem;
                font-weight: 600;
                color: #1e3c72;
                margin-bottom: 1rem;
                border-left: 4px solid #1e3c72;
                padding-left: 8px;
            }
            
            /* Value Insight Box styling */
            .insight-box {
                background-color: #f8f9fa;
                border-left: 5px solid #1e3c72;
                padding: 1.5rem;
                border-radius: 8px;
                margin: 1.5rem 0;
            }
        </style>
    """, unsafe_allow_html=True)

    # Header Block consistent with RiskSphere style
    st.markdown("""
    <div class="header-container">
        <div class="header-title">🚗 AutoPulse</div>
        <div class="header-subtitle">Estimate used car resale market value based on vehicle specifications</div>
    </div>
    """, unsafe_allow_html=True)

    # Load data & train model with error handling
    try:
        df = load_data()
        model, encoders, feature_cols, mae, rmse, r2, importance_df = train_model(df)
    except Exception as e:
        st.error(f"❌ Failed to load data or train model. Detailed error: {e}")
        return

    # Populate dropdown options from unique values in dataset
    brands = sorted(df['brand'].unique())
    fuel_types = sorted(df['fuel_type'].unique())
    transmissions = sorted(df['transmission'].unique())
    accidents = sorted(df['accident'].unique())
    clean_titles = sorted(df['clean_title'].unique())
    
    def get_default_idx(lst, val):
        try:
            return lst.index(val)
        except ValueError:
            return 0

    # Layout: 2 Columns for Main UI (RiskSphere Style)
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="section-title">Car Details Input</div>', unsafe_allow_html=True)
        
        # Inputs grouped in sub-columns for clean, professional layout
        c_brand, c_year = st.columns(2)
        with c_brand:
            brand_input = st.selectbox(
                "Brand / Manufacturer", 
                options=brands,
                index=get_default_idx(brands, "Toyota")
            )
        with c_year:
            model_year_input = st.slider(
                "Model Year", 
                min_value=1990, 
                max_value=2024, 
                value=2018
            )
            
        c_milage, c_fuel = st.columns(2)
        with c_milage:
            milage_input = st.number_input(
                "Mileage (miles)", 
                min_value=0, 
                max_value=500000, 
                value=50000,
                step=5000
            )
        with c_fuel:
            fuel_type_input = st.selectbox(
                "Fuel Type", 
                options=fuel_types,
                index=get_default_idx(fuel_types, "Gasoline")
            )
            
        c_trans, c_acc = st.columns(2)
        with c_trans:
            transmission_input = st.selectbox(
                "Transmission", 
                options=transmissions,
                index=0
            )
        with c_acc:
            accident_input = st.selectbox(
                "Accident History", 
                options=accidents,
                index=get_default_idx(accidents, "None reported")
            )
            
        c_title, c_hp = st.columns(2)
        with c_title:
            clean_title_input = st.selectbox(
                "Clean Title", 
                options=clean_titles,
                index=get_default_idx(clean_titles, "Yes")
            )
        with c_hp:
            default_hp = float(df['engine_hp'].median())
            engine_hp_input = st.number_input(
                "Engine Horsepower (HP)", 
                min_value=30.0, 
                max_value=1000.0, 
                value=default_hp,
                step=10.0
            )
            
        default_size = float(df['engine_size_l'].median())
        engine_size_l_input = st.number_input(
            "Engine Size (Liters)", 
            min_value=0.0, 
            max_value=10.0, 
            value=default_size,
            step=0.1
        )
        
        predict_btn = st.button("Predict Price", type="primary", use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Price Prediction Output</div>', unsafe_allow_html=True)
        
        if predict_btn:
            # Calculate derived car age
            max_year = int(df['model_year'].max())
            baseline_year = max_year if max_year >= 2024 else 2024
            car_age = baseline_year - model_year_input

            # Build single-row dictionary with encoded categoricals and native numeric types
            raw_categoricals = {
                'brand': brand_input,
                'fuel_type': fuel_type_input,
                'transmission': transmission_input,
                'accident': accident_input,
                'clean_title': clean_title_input,
            }

            row_dict = {}
            for col, raw_val in raw_categoricals.items():
                val = str(raw_val)
                if val in encoders[col].classes_:
                    row_dict[col] = int(encoders[col].transform([val])[0])
                else:
                    row_dict[col] = 0

            row_dict['car_age'] = int(car_age)
            row_dict['milage'] = float(milage_input)
            row_dict['engine_hp'] = float(engine_hp_input)
            row_dict['engine_size_l'] = float(engine_size_l_input)

            # Construct final input_data DataFrame in one step and reorder to match feature_cols
            input_data = pd.DataFrame([row_dict])[feature_cols]
            
            # Run Prediction
            try:
                predicted_price = float(model.predict(input_data)[0])
                predicted_price = max(0.0, predicted_price)
                
                # Display predicted price as currency metric
                st.subheader("Price Prediction")
                st.metric(
                    label="Estimated Resale Price", 
                    value=f"${predicted_price:,.2f}"
                )
                
                # Value Insight Comparison with safety fallbacks
                brand_filtered = df[df['brand'] == brand_input]['price']
                if len(brand_filtered) > 0 and brand_filtered.mean() > 0:
                    brand_avg_price = float(brand_filtered.mean())
                    brand_min_price = float(brand_filtered.min())
                    brand_max_price = float(brand_filtered.max())
                else:
                    brand_avg_price = float(df['price'].mean())
                    brand_min_price = float(df['price'].min())
                    brand_max_price = float(df['price'].max())
                    
                diff = predicted_price - brand_avg_price
                percent_diff = (diff / brand_avg_price) * 100 if brand_avg_price > 0 else 0.0

                # Price position progress bar within brand price range
                if brand_max_price > brand_min_price:
                    norm_pos = min(1.0, max(0.0, (predicted_price - brand_min_price) / (brand_max_price - brand_min_price)))
                else:
                    norm_pos = 0.5

                st.caption(f"Price Position within **{brand_input}** Range (\\${brand_min_price:,.0f} - \\${brand_max_price:,.0f})")
                st.progress(norm_pos)

                st.subheader("💡 Market Context & Value Insight")
                if diff > 0:
                    insight_text = (
                        f"The estimated price of **\\${predicted_price:,.2f}** *is* "
                        f"**\\${diff:,.2f} (+{percent_diff:.1f}%) above** "
                        f"the average price of **\\${brand_avg_price:,.2f}** "
                        f"for **{brand_input}** listings in the dataset."
                    )
                    print("DEBUG MARKET INSIGHT TEXT:", insight_text)
                    st.markdown(insight_text)
                    st.info("This premium might be driven by lower mileage, higher horsepower, a cleaner accident history, or a newer model year.")
                else:
                    insight_text = (
                        f"The estimated price of **\\${predicted_price:,.2f}** *is* "
                        f"**\\${abs(diff):,.2f} ({percent_diff:.1f}%) below** "
                        f"the average price of **\\${brand_avg_price:,.2f}** "
                        f"for **{brand_input}** listings in the dataset."
                    )
                    print("DEBUG MARKET INSIGHT TEXT:", insight_text)
                    st.markdown(insight_text)
                    st.success("This listing appears to represent a higher value or budget-friendly option relative to the brand average.")
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")
        else:
            st.info("👈 Enter vehicle specifications and click **Predict Price** to estimate the resale value.")

        # Average brand price for top 10 brands
        st.subheader("📈 Average Price of Popular Brands")
        st.write("Comparison of the average listing price for the top 10 most common manufacturers in the dataset.")
        
        top_10_brands = df['brand'].value_counts().head(10).index
        brand_summary = df[df['brand'].isin(top_10_brands)].groupby('brand')['price'].mean().reset_index()
        brand_summary = brand_summary.sort_values(by='price', ascending=False)
        
        chart_data = brand_summary.rename(columns={'brand': 'Brand', 'price': 'Average Price ($)'}).set_index('Brand')
        st.bar_chart(chart_data)

    # Expandable section for model performance
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📊 Model Performance", expanded=False):
        st.write("The model is trained on-the-fly using an XGBoost Regressor and is cached in-memory.")
        col1_m, col2_m, col3_m = st.columns(3)
        col1_m.metric("Mean Absolute Error (MAE)", f"${mae:,.2f}")
        col2_m.metric("Root Mean Squared Error (RMSE)", f"${rmse:,.2f}")
        col3_m.metric("R² Score (Variance Explained)", f"{r2:.4f}")
        
        st.subheader("Top Feature Importances")
        st.dataframe(importance_df, use_container_width=True, hide_index=True)

    # Footer banner matching header styling
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            padding: 1.5rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
        ">
            <div style="font-size: 1.1rem; font-weight: 500; margin-bottom: 0.4rem;">
                Developed by <b>Hafiz Mateen Afzal</b> ❤️
            </div>
            <div style="font-size: 0.85rem; opacity: 0.85; font-weight: 300; letter-spacing: 0.5px;">
                RCM Professional | AI & Automation Enthusiast
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
