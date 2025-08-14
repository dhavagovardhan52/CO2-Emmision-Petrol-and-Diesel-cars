# Importing libraries-----------------------------------------------------------------------------------------
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

# Creating Sidebar-------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("# CO2 Emissions by Vehicle")
    user_input = st.selectbox('Please select', ('Visulization', 'Model')) 

# Load the vehicle dataset
df = pd.read_csv('co2 Emissions.csv')

# Map Fuel Types and drop natural gas rows
fuel_type_mapping = {
    "Z": "Premium Gasoline", "X": "Regular Gasoline", "D": "Diesel",
    "E": "Ethanol(E85)", "N": "Natural Gas"
}
df["Fuel Type"] = df["Fuel Type"].map(fuel_type_mapping)
df_natural = df[~df["Fuel Type"].str.contains("Natural Gas")].reset_index(drop=True)

# Remove outliers
df_new = df_natural[['Engine Size(L)', 'Cylinders', 'Fuel Consumption Comb (L/100 km)', 'CO2 Emissions(g/km)']]
df_new_model = df_new[(np.abs(stats.zscore(df_new)) < 1.9).all(axis=1)]

# Visualization Section -------------------------------------------------------------------------------------
if user_input == 'Visulization':
    st.title('CO2 Emissions by Vehicle')
    st.header("Dataset")
    st.write(df)

    # Helper function for value counts plotting
    def plot_value_counts(data, col_name, title, rotation=75, figsize=(15,6)):
        counts = data[col_name].value_counts().reset_index()
        counts.columns = [col_name, 'Count']
        fig, ax = plt.subplots(figsize=figsize)
        sns.barplot(data=counts, x=col_name, y='Count', ax=ax)
        ax.set_title(title)
        ax.set_xlabel(col_name)
        ax.set_ylabel("Count")
        plt.xticks(rotation=rotation)
        ax.bar_label(ax.containers[0], fontsize=7)
        st.pyplot(fig)
        return counts

    # Brands
    st.subheader('Brands of Cars')
    df_brand = plot_value_counts(df, 'Make', "Car Companies and Their Cars")
    st.write(df_brand)

    # Top 25 Models
    st.subheader('Top 25 Models of Cars')
    df_model = df['Model'].value_counts().reset_index()
    df_model.columns = ['Model', 'Count']
    fig, ax = plt.subplots(figsize=(20,6))
    sns.barplot(data=df_model[:25], x="Model", y="Count", ax=ax)
    plt.xticks(rotation=75)
    ax.bar_label(ax.containers[0])
    st.pyplot(fig)
    st.write(df_model)

    # Vehicle Class
    st.subheader('Vehicle Class')
    df_vehicle_class = plot_value_counts(df, 'Vehicle Class', "All Vehicle Classes", rotation=75, figsize=(20,5))
    st.write(df_vehicle_class)

    # Engine Sizes
    st.subheader('Engine Sizes of Cars')
    df_engine_size = plot_value_counts(df, 'Engine Size(L)', "All Engine Sizes", rotation=90, figsize=(20,6))
    st.write(df_engine_size)

    # Cylinders
    st.subheader('Cylinders')
    df_cylinders = plot_value_counts(df, 'Cylinders', "All Cylinders", rotation=90, figsize=(20,6))
    st.write(df_cylinders)

    # Transmission Mapping
    transmission_mapping = {
        "A4": "Automatic", "A5": "Automatic", "A6": "Automatic", "A7": "Automatic", "A8": "Automatic", "A9": "Automatic", "A10": "Automatic",
        "AM5": "Automated Manual", "AM6": "Automated Manual", "AM7": "Automated Manual", "AM8": "Automated Manual", "AM9": "Automated Manual",
        "AS4": "Automatic with Select Shift", "AS5": "Automatic with Select Shift", "AS6": "Automatic with Select Shift", "AS7": "Automatic with Select Shift",
        "AS8": "Automatic with Select Shift", "AS9": "Automatic with Select Shift", "AS10": "Automatic with Select Shift",
        "AV": "Continuously Variable", "AV6": "Continuously Variable", "AV7": "Continuously Variable", "AV8": "Continuously Variable", "AV10": "Continuously Variable",
        "M5": "Manual", "M6": "Manual", "M7": "Manual"
    }
    df["Transmission"] = df["Transmission"].map(transmission_mapping)

    st.subheader('Transmission')
    df_transmission = plot_value_counts(df, 'Transmission', "All Transmissions", rotation=90, figsize=(20,5))
    st.write(df_transmission)

    # Fuel Type
    st.subheader('Fuel Type')
    df_fuel_type = plot_value_counts(df, 'Fuel Type', "All Fuel Types", rotation=90, figsize=(20,5))
    st.text("Dropped 'Natural Gas' due to insufficient data.")
    st.write(df_fuel_type)

    # After removing Natural Gas
    st.subheader('After removing Natural Gas data')
    df_ftype = plot_value_counts(df_natural, 'Fuel Type', "Fuel Types without Natural Gas", rotation=90, figsize=(20,5))
    st.write(df_ftype)

    # CO2 variation with Brand
    st.subheader('CO2 Emission variation with Brand')
    df_co2_make = df.groupby('Make')['CO2 Emissions(g/km)'].mean().sort_values().reset_index()
    fig, ax = plt.subplots(figsize=(20,5))
    sns.barplot(data=df_co2_make, x="Make", y="CO2 Emissions(g/km)", ax=ax)
    plt.xticks(rotation=90)
    ax.bar_label(ax.containers[0], fontsize=8, fmt='%.1f')
    st.pyplot(fig)


    # Box plots before removing outliers
    st.header("Box Plots")
    fig, axs = plt.subplots(2, 2, figsize=(20,10))
    features = ['Engine Size(L)', 'Cylinders', 'Fuel Consumption Comb (L/100 km)', 'CO2 Emissions(g/km)']
    for ax, feature in zip(axs.flatten(), features):
        ax.boxplot(df_new[feature])
        ax.set_title(feature)
    st.pyplot(fig)

    st.text("Outliers are present in our dataset")
    st.write(f"Before removing outliers: {len(df)} rows")
    st.write(f"After removing outliers: {len(df_new_model)} rows")

    # Box plots after removing outliers
    st.subheader("Boxplots after removing outliers")
    fig, axs = plt.subplots(2, 2, figsize=(20,10))
    for ax, feature in zip(axs.flatten(), features):
        ax.boxplot(df_new_model[feature])
        ax.set_title(feature)
    st.pyplot(fig)

# Model Section ----------------------------------------------------------------------------------------------
else:
    X = df_new_model[['Engine Size(L)', 'Cylinders', 'Fuel Consumption Comb (L/100 km)']]
    y = df_new_model['CO2 Emissions(g/km)']
    model = RandomForestRegressor().fit(X, y)

    st.title('CO2 Emission Prediction')
    st.write('Enter vehicle specs to predict CO2 emissions.')

    selected_make = st.selectbox("Select Make", sorted(df["Make"].unique()))
    selected_model = st.selectbox("Select Model", sorted(df["Model"].unique()))
    selected_vehiclass = st.selectbox("Select Vehicle Class", sorted(df["Vehicle Class"].unique()))
    engine_size = st.number_input('Engine Size(L)', step=0.1, format="%.1f")
    cylinders = st.number_input('Cylinders', min_value=2, max_value=16, step=1)
    selected_Transmission = st.selectbox("Select Transmission", sorted(df["Transmission"].unique()))    
    selected_FuelType = st.selectbox("Select Fuel Type", sorted(df["Fuel Type"].unique()))
    fuel_consumption = st.slider('Fuel Consumption Comb (L/100 km)', min_value=4.0, max_value=50.0, step=0.1, format="%.1f")

    # Match the same column order used in training
    input_data = [[engine_size, cylinders, fuel_consumption]]
    predicted_co2 = model.predict(input_data)

    st.write(f'Predicted CO2 Emissions: {predicted_co2[0]:.2f} g/km')
