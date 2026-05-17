import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Utah Real Estate Intelligence",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- THEME / CUSTOM CSS ---
st.markdown("""
    <style>
    [data-testid="stMetricValue"] {
        font-size: 32px;
        color: #1E3A8A;
    }
    .main-header {
        font-family: 'Inter', sans-serif;
        color: #1E3A8A;
        font-weight: 800;
        margin-bottom: 2rem;
    }
    .card {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HELPERS ---
@st.cache_resource
def load_resources():
    # Load the trained model and features
    model_path = os.path.join('project', 'house_model.pkl')
    data_path = 'utah_housing_final.csv'
    
    if not os.path.exists(model_path):
        return None, None
        
    model_data = joblib.load(model_path)
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip() # Strip whitespace from column names
    
    # Clean raw data for the app
    cols_to_clean = ['Number bathroom', 'Number bedrooms', 'Square Footage', 'Price']
    for col in cols_to_clean:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return model_data, df

# --- APP LOGIC ---
model_data, raw_df = load_resources()

if model_data is None:
    st.error("❌ Model not found! Please run 'model_building.py' first to generate 'project/house_model.pkl'.")
    st.stop()

model = model_data['model']
trained_features = model_data['features']

st.markdown("<h1 class='main-header'>🏠 Utah Real Estate Intelligence Dashboard</h1>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🎯 Single Prediction", "📊 Batch Processing"])

with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🔍 Property Search & Config")
        
        # 1. City Selection (Dropdown)
        cities = ["Draper", "Lehi", "Sandy"]
        selected_city = st.selectbox("Select City", options=cities, index=0)
        
        # 2. Address Search (Text Input)
        search_address = st.text_input("Search Address (Optional)", placeholder="Enter address to pull real data...")
        
        # 3. Pull Data if Address Found
        real_price = None
        default_beds, default_baths, default_sqft = 3.0, 2.0, 2000.0
        
        if search_address:
            # Match using stripped column names
            match = raw_df[raw_df['Address of the house'].str.contains(search_address, case=False, na=False)]
            if not match.empty:
                house_row = match.iloc[0]
                st.success(f"✅ Found: {house_row['Address of the house']}")
                real_price = house_row.get('Price')
                default_beds = float(house_row.get('Number bedrooms', 3.0)) if pd.notnull(house_row.get('Number bedrooms')) else 3.0
                default_baths = float(house_row.get('Number bathroom', 2.0)) if pd.notnull(house_row.get('Number bathroom')) else 2.0
                default_sqft = float(house_row.get('Square Footage', 2000.0)) if pd.notnull(house_row.get('Square Footage')) else 2000.0
                # Update selected city to match the house
                selected_city = house_row.get('location', selected_city)
            else:
                st.warning("❓ Address not found. Using manual inputs below.")

        # 4. Manual Overrides / Inputs
        beds = st.number_input("Number of Bedrooms", min_value=0.0, max_value=20.0, value=float(default_beds), step=1.0)
        baths = st.number_input("Number of Bathrooms", min_value=0.0, max_value=20.0, value=float(default_baths), step=0.5)
        sqft = st.number_input("Square Footage", min_value=0.0, max_value=20000.0, value=float(default_sqft), step=50.0)

    with col2:
        # Prepare Input for Prediction
        input_data = {
            'Number bathroom': baths,
            'Number bedrooms': beds,
            'Square Footage': sqft,
            'city_Draper': 1 if selected_city == 'Draper' else 0,
            'city_Lehi': 1 if selected_city == 'Lehi' else 0,
            'city_Sandy': 1 if selected_city == 'Sandy' else 0,
            'total_rooms': beds + baths,
            'bath_bed_ratio': (baths / beds) if beds > 0 else 0
        }
        
        input_df = pd.DataFrame([input_data])
        input_df = input_df[trained_features]
        
        # Predict Current Price
        current_prediction = model.predict(input_df)[0]
        
        st.subheader("Market Analysis")
        
        m1, m2, m3 = st.columns(3)
        
        if real_price and not np.isnan(real_price):
            m1.metric("Actual Scraped Price", f"${real_price:,.0f}")
            diff = current_prediction - real_price
            m2.metric("AI Predicted Price", f"${current_prediction:,.0f}", f"{diff:,.0f} vs Scraped")
        else:
            m1.metric("AI Predicted Price", f"${current_prediction:,.0f}")
            m2.metric("Status", "Manual Config")
            
        st.divider()
        
        # Generate Forecast Data
        years = np.arange(2026, 2037)
        scenarios = {
            "Conservative (3%)": 0.03,
            "Moderate (6%)": 0.06,
            "Optimistic (9%)": 0.09
        }
        
        fig = go.Figure()
        
        for name, rate in scenarios.items():
            forecast = [current_prediction * ((1 + rate) ** (y - 2026)) for y in years]
            fig.add_trace(go.Scatter(x=years, y=forecast, name=name, mode='lines+markers'))
            
            if name == "Moderate (6%)":
                final_val = forecast[-1]
                m3.metric("Est. Value (2036)", f"${final_val:,.0f}", f"+{((final_val/current_prediction)-1)*100:.1f}%")

        fig.update_layout(
            title="10-Year Appreciation Projection",
            xaxis_title="Year",
            yaxis_title="Estimated Price ($)",
            legend_title="Growth Scenarios",
            template="plotly_white",
            height=450
        )
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Batch Prediction Pipeline")
    st.write("Upload a CSV file or use the current dataset to generate bulk predictions.")
    
    source = st.radio("Select Data Source", ["Use Current Noisy Dataset", "Upload New CSV"])
    
    target_df = None
    if source == "Use Current Noisy Dataset":
        target_df = raw_df.copy()
    else:
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        if uploaded_file:
            target_df = pd.read_csv(uploaded_file)
            target_df.columns = target_df.columns.str.strip() # Strip uploaded file headers too

    if target_df is not None:
        if st.button("🚀 Run Batch Predictions"):
            with st.spinner("Processing..."):
                try:
                    # Fast preprocessing for batch
                    batch_df = target_df.copy()
                    
                    # Ensure all required columns exist or fill with 0
                    for col in ['Number bathroom', 'Number bedrooms', 'Square Footage']:
                        if col not in batch_df.columns:
                            st.warning(f"⚠️ Column '{col}' not found. Filling with median/default.")
                            batch_df[col] = 0
                        
                        batch_df[col] = pd.to_numeric(batch_df[col], errors='coerce').fillna(batch_df[col].median() if not batch_df[col].empty else 0)

                    batch_df['total_rooms'] = batch_df['Number bedrooms'] + batch_df['Number bathroom']
                    batch_df['bath_bed_ratio'] = (batch_df['Number bathroom'] / batch_df['Number bedrooms']).replace([np.inf, -np.inf], 0).fillna(0)
                    
                    # OHE City
                    for c in ['Draper', 'Lehi', 'Sandy']:
                        batch_df[f'city_{c}'] = (batch_df['location'].str.strip() == c).astype(int) if 'location' in batch_df.columns else 0
                    
                    # Ensure all trained features are present
                    for feat in trained_features:
                        if feat not in batch_df.columns:
                            batch_df[feat] = 0
                            
                    X_batch = batch_df[trained_features]
                    target_df['Predicted_Price'] = model.predict(X_batch)
                    
                    st.success(f"✅ Batch prediction complete for {len(target_df)} records!")
                    st.dataframe(target_df.head(20))
                    
                    # Download link
                    csv = target_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name='utah_housing_predictions.csv',
                        mime='text/csv',
                    )
                except Exception as e:
                    st.error(f"Error during batch processing: {e}")
