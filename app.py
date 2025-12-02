import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np

# Load the trained Random Forest model
model = joblib.load('rf_model.pkl')

# Load the feature column names used during training
with open('feature_column.json', 'r') as f:
    feature_columns = json.load(f)

# Streamlit App Title
st.title('Netflix Customer Churn Prediction')
st.write('Enter customer details to predict churn likelihood.')

# --- Input Features --- #
st.header('Customer Information')

# Numeric inputs
age = st.slider('Age', 18, 70, 30)
watch_hours = st.number_input('Total Watch Hours (last month)', min_value=0.0, max_value=40.0, value=10.0, step=0.1)
last_login_days = st.slider('Days since last login', 1, 60, 15)
monthly_fee = st.number_input('Monthly Fee ($)', min_value=5.0, max_value=20.0, value=12.0, step=0.01)
number_of_profiles = st.slider('Number of Profiles', 1, 5, 2)
avg_watch_time_per_day = st.number_input('Average Watch Time Per Day (hours)', min_value=0.0, max_value=9.0, value=1.0, step=0.01)

# Categorical inputs
gender = st.selectbox('Gender', ['Male', 'Female', 'Other'])
subscription_type = st.selectbox('Subscription Type', ['Basic', 'Standard', 'Premium'])
region = st.selectbox('Region', ['Africa', 'Asia', 'Europe', 'North America', 'Oceania', 'South America'])
device = st.selectbox('Device', ['Desktop', 'Laptop', 'Mobile', 'TV', 'Tablet'])
payment_method = st.selectbox('Payment Method', ['Credit Card', 'Crypto', 'Debit Card', 'Gift Card', 'PayPal'])
favorite_genre = st.selectbox('Favorite Genre', ['Action', 'Comedy', 'Documentary', 'Drama', 'Horror', 'Romance', 'Sci-Fi'])

# --- Feature Engineering (replicate logic from training) ---
def create_engineered_features(data):
    # Activity score
    data['activity_score'] = data['watch_hours'] + data['avg_watch_time_per_day'] * 10 - data['last_login_days']

    # Revenue contribution
    data['revenue_contribution'] = data['monthly_fee'] * data['number_of_profiles']

    # Engagement level
    if data['avg_watch_time_per_day'] < 0.5:
        data['engagement_level'] = 'Low'
    elif data['avg_watch_time_per_day'] < 2:
        data['engagement_level'] = 'Medium'
    else:
        data['engagement_level'] = 'High'

    # Inactivity level
    if data['last_login_days'] <= 5:
        return "Active"
    elif data['last_login_days'] <= 15:
        return "Semi-active"
    else:
        return "Inactive"

def inactivity_category(x):
    if x <= 5:
        return "Active"
    elif x <= 15:
        return "Semi-active"
    else:
        return "Inactive"

# Create a dictionary for user input
user_input = {
    'age': age,
    'watch_hours': watch_hours,
    'last_login_days': last_login_days,
    'monthly_fee': monthly_fee,
    'number_of_profiles': number_of_profiles,
    'avg_watch_time_per_day': avg_watch_time_per_day,
    'gender': gender,
    'subscription_type': subscription_type,
    'region': region,
    'device': device,
    'payment_method': payment_method,
    'favorite_genre': favorite_genre
}

# Convert to DataFrame and apply feature engineering
input_df = pd.DataFrame([user_input])

# Activity score
input_df['activity_score'] = input_df['watch_hours'] + input_df['avg_watch_time_per_day'] * 10 - input_df['last_login_days']

# Revenue contribution
input_df['revenue_contribution'] = input_df['monthly_fee'] * input_df['number_of_profiles']

# Engagement level
input_df['engagement_level'] = input_df['avg_watch_time_per_day'].apply(lambda x: "Low" if x < 0.5 else ("Medium" if x < 2 else "High"))

# Inactivity level
input_df['inactivity_level'] = input_df['last_login_days'].apply(inactivity_category)

# One-hot encode categorical features, ensuring consistency with training data
# Define categorical columns used for get_dummies in training
categorical_cols_for_dummies = [
    'gender', 'subscription_type', 'region', 'device',
    'payment_method', 'favorite_genre', 'engagement_level', 'inactivity_level'
]

# Convert columns to 'category' dtype to ensure all possible categories are known to get_dummies
# This step is crucial for consistent one-hot encoding, even if drop_first=True is used.
# We need to explicitly define all possible categories for each column to ensure consistency.
all_possible_categories = {
    'gender': ['Female', 'Male', 'Other'],
    'subscription_type': ['Basic', 'Premium', 'Standard'],
    'region': ['Africa', 'Asia', 'Europe', 'North America', 'Oceania', 'South America'],
    'device': ['Desktop', 'Laptop', 'Mobile', 'TV', 'Tablet'],
    'payment_method': ['Credit Card', 'Crypto', 'Debit Card', 'Gift Card', 'PayPal'],
    'favorite_genre': ['Action', 'Comedy', 'Documentary', 'Drama', 'Horror', 'Romance', 'Sci-Fi'],
    'engagement_level': ['Low', 'Medium', 'High'], # These are defined by the function create_engineered_features
    'inactivity_level': ['Active', 'Semi-active', 'Inactive'] # These are defined by the function create_engineered_features
}

for col, cats in all_possible_categories.items():
    # Ensure the column exists in input_df before attempting to convert to Categorical
    if col in input_df.columns:
        input_df[col] = pd.Categorical(input_df[col], categories=cats)
    else:
        # If a categorical column is missing, create it with a default/NaN value
        # This handles cases where certain categories might not be present in a single input row
        input_df[col] = pd.Categorical([], categories=cats) # Create an empty categorical series

# Apply one-hot encoding (drop_first=True to match training)
input_df_encoded = pd.get_dummies(input_df, columns=categorical_cols_for_dummies, drop_first=True)

# Align columns with the model's expected feature columns
# Create an empty DataFrame with all expected feature columns
final_input_df = pd.DataFrame(columns=feature_columns)

# Add values from input_df_encoded, aligning by column names
for col in input_df_encoded.columns:
    if col in final_input_df.columns:
        final_input_df[col] = input_df_encoded[col]

# Fill any missing columns (due to drop_first=True or unseen categories) with 0
final_input_df = final_input_df.fillna(0)

# Ensure all columns are numeric, as expected by the model
final_input_df = final_input_df.astype(float)

# --- Prediction --- #
if st.button('Predict Churn'):
    prediction = model.predict(final_input_df)
    prediction_proba = model.predict_proba(final_input_df)[:, 1]

    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error(f'The customer is likely to CHURN! (Probability: {prediction_proba[0]:.2%})')
        st.markdown('<style>div.stAlert:has(.stMarkdown) {color: red;}</style>', unsafe_allow_html=True)
    else:
        st.success(f'The customer is likely to remain ACTIVE. (Probability: {prediction_proba[0]:.2%})')
        st.markdown('<style>div.stAlert:has(.stMarkdown) {color: green;}</style>', unsafe_allow_html=True)

    st.write('---')
    st.subheader('Feature values for prediction:')
    st.write(user_input)
    st.write('Engineered Features:')
    st.write(input_df[['activity_score', 'revenue_contribution', 'engagement_level', 'inactivity_level']])
