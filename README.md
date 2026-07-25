# 🚗 AutoPulse

A **used car price prediction tool** built with Streamlit and XGBoost that helps buyers and sellers estimate fair market value for a vehicle based on its specifications.

Enter vehicle details such as brand, model year, mileage, engine specs, transmission, and accident history — the application returns an estimated resale market value along with interactive market context comparing the prediction to brand average pricing.

---

## Data Source

The dataset used in this project is [**Used Car Price Prediction Dataset**](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) by taeefnajib on Kaggle. It contains ~4,000 used-car listings with price, mileage, engine specifications, fuel type, transmission, accident history, and title status.

---

## Tech Stack

| Layer            | Technology                         |
|------------------|------------------------------------|
| UI / Frontend    | Streamlit                          |
| ML Model         | XGBoost (`XGBRegressor`)           |
| Preprocessing    | scikit-learn (`LabelEncoder`)      |
| Data Handling    | pandas, NumPy                      |

---

## How It Works

### Features Used

The model is trained on **9 key features** selected from the dataset:

| Feature         | Type        | Description                                       |
|-----------------|-------------|---------------------------------------------------|
| `brand`         | Categorical | Manufacturer (e.g. Toyota, BMW, Ford)             |
| `fuel_type`     | Categorical | Gasoline, Diesel, Hybrid, Electric, etc.          |
| `transmission`  | Categorical | Automatic, Manual, Dual Shift, etc.               |
| `accident`      | Categorical | "None reported" or accident history record        |
| `clean_title`   | Categorical | Whether the vehicle has a clean title (Yes/No)    |
| `car_age`       | Numerical   | Vehicle age derived from `model_year`             |
| `milage`        | Numerical   | Odometer reading in miles                         |
| `engine_hp`     | Numerical   | Horsepower, extracted from raw `engine` text      |
| `engine_size_l` | Numerical   | Displacement in liters, extracted from `engine`   |

> *Note: High-cardinality/low-signal fields such as specific trim model and exact exterior/interior colors are dropped to focus training on primary market-value signals.*

### Engine-Spec Text Parsing

One distinctive feature engineering step in this pipeline is extracting structured numeric data from the raw `engine` text column (e.g., `"300.0HP 3.7L V6 Cylinder Engine Flex Fuel Capable"`). The data loading module uses regular expressions to extract:

- **Engine Horsepower (`engine_hp`)**: Matches numeric patterns preceding `HP` or `Hp`.
- **Engine Size in Liters (`engine_size_l`)**: Matches numeric displacement values preceding `L` or `Liter(s)`.

Unparseable values automatically fall back to the dataset median (~310 HP and 3.5 L respectively). Over 80% of horsepower values and 94% of engine displacement values are parsed successfully from raw text.

### Model Approach

1. **Data Cleaning**: Non-numeric currency symbols and commas are stripped from `price` and `milage`. Extreme price and mileage outliers are capped at the 1st and 99th percentiles.
2. **Encoding**: Categorical features are encoded using `LabelEncoder` per feature column to ensure seamless mapping during UI inference.
3. **Training & Validation**: Split into train and test sets (80/20 split). An XGBoost Regressor (`XGBRegressor`) is trained with 200 estimators and a learning rate of 0.05.
4. **Performance Caching**: Data loading is cached with `@st.cache_data` and model training is cached with `@st.cache_resource`, ensuring fast load times and instant inference.

### Model Evaluation (Test Set)

| Metric | Value | Description |
|--------|-------|-------------|
| **MAE** | **$9,421.88** | Mean Absolute Error |
| **RMSE** | **$19,702.58** | Root Mean Squared Error |
| **R²** | **0.7978** | Variance Explained (~79.8%) |

> **Feature Importance Insights**: Mileage (`milage` ~32.7%) and engine displacement (`engine_size_l` ~25.1%) are the primary drivers of vehicle valuation, followed by engine horsepower (`engine_hp` ~12.7%) and manufacturer brand (`brand` ~10.4%). Features like transmission, car age, clean title status, fuel type, and accident history each contribute smaller incremental signals (< 5.2% each).

---

## Local Setup Instructions

```bash
# 1. Clone the repository
git clone <repo-url>
cd CarPricePredictor

# 2. Ensure used_cars.csv is present in the project root directory
# (Download from Kaggle if needed)

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit web application
streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.
