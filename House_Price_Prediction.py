
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle

from scipy.stats import randint

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.write("Predict house prices using Random Forest Regression.")
st.divider()


@st.cache_data
def load_data():
    return pd.read_csv("house_price_regression_dataset.csv")


try:
    df = load_data()
except FileNotFoundError:
    st.error("house_price_regression_dataset.csv not found. Keep it in the same folder as House_Price_Prediction.py.")
    st.stop()

features = [
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality"
]

target = "House_Price"

required_columns = features + [target]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error(f"Missing columns in dataset: {missing_columns}")
    st.stop()

# Use only the required columns
df = df[required_columns].copy()

# Convert columns to numeric
for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows with missing target values
df = df.dropna(subset=[target])

if df.empty:
    st.error("No valid House_Price values were found in the dataset.")
    st.stop()

X = df[features]
Y = df[target]

st.sidebar.title("House Price Prediction")

menu = st.sidebar.selectbox(
    "Select Option",
    [
        "Home",
        "Show Dataset",
        "Univariate Analysis",
        "Bivariate Analysis",
        "Multivariate Analysis",
        "Model Training",
        "House Price Prediction"
    ]
)


if menu == "Home":

    st.subheader("Project Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", len(df))
    c2.metric("Input Features", len(features))
    c3.metric("Target Variable", "House_Price")

    st.subheader("Dataset Information")

    st.write("This project predicts house prices using seven input features.")

    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Project Workflow")

    st.write("""
    1. Load the house price dataset.
    2. Perform Exploratory Data Analysis.
    3. Split the dataset into training and testing sets.
    4. Train Random Forest using GridSearchCV.
    5. Train Random Forest using RandomizedSearchCV.
    6. Compare both models using evaluation metrics.
    7. Select the best model.
    8. Predict the price of a new house.
    """)


elif menu == "Show Dataset":

    st.subheader("House Price Dataset")

    st.write("Dataset Shape:", df.shape)

    st.dataframe(df, use_container_width=True)

    st.subheader("Dataset Information")

    st.write(df.dtypes.astype(str).to_frame("Data Type"))

    st.subheader("Missing Values")

    missing = df.isnull().sum().to_frame("Missing Values")

    st.dataframe(missing)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)



elif menu == "Univariate Analysis":

    st.subheader("Univariate Analysis")

    col = st.selectbox(
        "Select Column",
        required_columns
    )

    fig1 = px.histogram(
        df,
        x=col,
        title=f"Distribution of {col}",
        marginal="box"
    )

    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.box(
        df,
        y=col,
        title=f"Boxplot of {col}"
    )

    st.plotly_chart(fig2, use_container_width=True)


elif menu == "Bivariate Analysis":

    st.subheader("Bivariate Analysis")

    col1, col2 = st.columns(2)

    x_col = col1.selectbox(
        "Select X Column",
        features
    )

    y_col = col2.selectbox(
        "Select Y Column",
        [col for col in required_columns if col != x_col],
        index=features.index("House_Price") if "House_Price" in features else 0
    )

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        title=f"{x_col} vs {y_col}",
        trendline="ols"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation")

    st.write(
        f"Correlation between {x_col} and {y_col}: "
        f"{df[[x_col, y_col]].corr().iloc[0, 1]:.4f}"
    )


elif menu == "Multivariate Analysis":

    st.subheader("Correlation Heatmap")

    corr = df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="House Price Dataset Correlation"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Relationship with House Price")

    feature_corr = (
        corr[target]
        .drop(target)
        .sort_values(ascending=False)
        .reset_index()
    )

    feature_corr.columns = ["Feature", "Correlation"]

    fig2 = px.bar(
        feature_corr,
        x="Feature",
        y="Correlation",
        title="Feature Correlation with House Price"
    )

    st.plotly_chart(fig2, use_container_width=True)



elif menu == "Model Training":

    st.subheader("Random Forest Model Training")

    st.write("Compare GridSearchCV and RandomizedSearchCV.")

    test_size = st.sidebar.slider(
        "Test Size",
        min_value=0.10,
        max_value=0.40,
        value=0.20,
        step=0.05
    )

    cv = st.sidebar.selectbox(
        "Cross Validation",
        [3, 5, 10],
        index=0
    )

    st.info(
        f"Training data: {int((1-test_size)*100)}% | "
        f"Testing data: {int(test_size*100)}% | "
        f"Cross Validation: {cv}-fold"
    )

    if st.button("Train Both Models", type="primary"):

        if len(df) <= cv:
            st.error("Not enough rows for the selected cross-validation.")
            st.stop()

        Xtrain, Xtest, Ytrain, Ytest = train_test_split(
            X,
            Y,
            test_size=test_size,
            random_state=42
        )

        # Pipeline: imputation is fitted inside each CV fold
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(random_state=42))
        ])


        param_grid = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10]
        }

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            n_jobs=1,
            scoring="neg_mean_squared_error",
            verbose=0
        )


        param_distributions = {
            "model__n_estimators": randint(50, 400),
            "model__max_depth": randint(5, 50),
            "model__min_samples_split": randint(2, 15),
            "model__min_samples_leaf": randint(1, 10)
        }

        random_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=20,
            cv=cv,
            random_state=42,
            n_jobs=1,
            scoring="neg_mean_squared_error",
            verbose=0
        )

        progress = st.progress(0)
        status = st.empty()

        try:

            status.write("Training GridSearchCV...")

            grid_search.fit(Xtrain, Ytrain)

            progress.progress(50)

            status.write("Training RandomizedSearchCV...")

            random_search.fit(Xtrain, Ytrain)

            progress.progress(100)


            best_grid = grid_search.best_estimator_

            pred_grid = best_grid.predict(Xtest)

            grid_mae = mean_absolute_error(Ytest, pred_grid)
            grid_mse = mean_squared_error(Ytest, pred_grid)
            grid_rmse = np.sqrt(grid_mse)
            grid_r2 = r2_score(Ytest, pred_grid)

            grid_cv_rmse = np.sqrt(-grid_search.best_score_)


            best_random = random_search.best_estimator_

            pred_random = best_random.predict(Xtest)

            random_mae = mean_absolute_error(Ytest, pred_random)
            random_mse = mean_squared_error(Ytest, pred_random)
            random_rmse = np.sqrt(random_mse)
            random_r2 = r2_score(Ytest, pred_random)

            random_cv_rmse = np.sqrt(-random_search.best_score_)


            results = {
                "GridSearchCV": {
                    "model": best_grid,
                    "params": grid_search.best_params_,
                    "cv_rmse": grid_cv_rmse,
                    "mae": grid_mae,
                    "mse": grid_mse,
                    "rmse": grid_rmse,
                    "r2": grid_r2,
                    "predictions": pred_grid
                },
                "RandomizedSearchCV": {
                    "model": best_random,
                    "params": random_search.best_params_,
                    "cv_rmse": random_cv_rmse,
                    "mae": random_mae,
                    "mse": random_mse,
                    "rmse": random_rmse,
                    "r2": random_r2,
                    "predictions": pred_random
                }
            }

            # Select best model using cross-validation RMSE
            best_method = min(
                results,
                key=lambda method: results[method]["cv_rmse"]
            )

            best_model = results[best_method]["model"]

            # Store everything for use on other pages
            st.session_state["results"] = results
            st.session_state["best_model"] = best_model
            st.session_state["best_method"] = best_method
            st.session_state["Xtest"] = Xtest
            st.session_state["Ytest"] = Ytest
            st.session_state["test_size"] = test_size
            st.session_state["cv"] = cv

            status.success("Both models trained successfully!")

        except Exception as e:
            status.empty()
            st.error(f"Model training failed: {e}")

    if "results" in st.session_state:

        results = st.session_state["results"]

        st.divider()

        st.subheader("Best Parameters")

        c1, c2 = st.columns(2)

        with c1:
            st.write("**GridSearchCV**")
            st.json(results["GridSearchCV"]["params"])

        with c2:
            st.write("**RandomizedSearchCV**")
            st.json(results["RandomizedSearchCV"]["params"])

        st.subheader("Model Performance Comparison")

        comparison = pd.DataFrame({
            "Metric": ["MAE", "MSE", "RMSE", "R2 Score", "CV RMSE"],
            "GridSearchCV": [
                results["GridSearchCV"]["mae"],
                results["GridSearchCV"]["mse"],
                results["GridSearchCV"]["rmse"],
                results["GridSearchCV"]["r2"],
                results["GridSearchCV"]["cv_rmse"]
            ],
            "RandomizedSearchCV": [
                results["RandomizedSearchCV"]["mae"],
                results["RandomizedSearchCV"]["mse"],
                results["RandomizedSearchCV"]["rmse"],
                results["RandomizedSearchCV"]["r2"],
                results["RandomizedSearchCV"]["cv_rmse"]
            ]
        })

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Best Model")

        best_method = st.session_state["best_method"]
        best_result = results[best_method]

        st.success(f"Best method: {best_method}")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("MAE", f"{best_result['mae']:,.2f}")
        c2.metric("MSE", f"{best_result['mse']:,.2f}")
        c3.metric("RMSE", f"{best_result['rmse']:,.2f}")
        c4.metric("R² Score", f"{best_result['r2']:.4f}")

        st.write(
            f"Best Cross-Validation RMSE: "
            f"{best_result['cv_rmse']:,.2f}"
        )

        st.caption(
            "The best method is selected using the lower cross-validation RMSE. "
            "Lower MAE, MSE and RMSE are better; higher R² is better."
        )

        st.subheader("Download Best Model")

        model_bundle = {
            "Pred_model": st.session_state["best_model"],
            "Model_Name": "RandomForestRegressor",
            "Best_Method": best_method,
            "Best_Params": best_result["params"],
            "Features": features,
            "Target": target
        }

        model_file = pickle.dumps(model_bundle)

        st.download_button(
            label="Download Best House Price Model",
            data=model_file,
            file_name="best_house_model.pkl",
            mime="application/octet-stream"
        )


elif menu == "House Price Prediction":

    st.subheader("Predict the Price of a New House")

    if "best_model" not in st.session_state:

        st.warning(
            "Please open Model Training and click Train Both Models first."
        )

    else:

        st.write("Enter the details of your house below.")

        with st.form("house_prediction_form"):

            c1, c2 = st.columns(2)

            with c1:

                square_footage = st.number_input(
                    "Square Footage",
                    min_value=1,
                    value=int(df["Square_Footage"].median())
                )

                num_bedrooms = st.number_input(
                    "Number of Bedrooms",
                    min_value=0,
                    value=int(df["Num_Bedrooms"].median()),
                    step=1
                )

                num_bathrooms = st.number_input(
                    "Number of Bathrooms",
                    min_value=0,
                    value=int(df["Num_Bathrooms"].median()),
                    step=1
                )

                year_built = st.number_input(
                    "Year Built",
                    min_value=1800,
                    max_value=2100,
                    value=int(df["Year_Built"].median()),
                    step=1
                )

            with c2:

                lot_size = st.number_input(
                    "Lot Size",
                    min_value=0.0,
                    value=float(df["Lot_Size"].median()),
                    step=0.1
                )

                garage_size = st.number_input(
                    "Garage Size",
                    min_value=0.0,
                    value=float(df["Garage_Size"].median()),
                    step=0.1
                )

                neighborhood_quality = st.number_input(
                    "Neighborhood Quality",
                    min_value=0,
                    max_value=10,
                    value=int(df["Neighborhood_Quality"].median()),
                    step=1
                )

            predict_button = st.form_submit_button(
                "Predict House Price",
                type="primary"
            )

        if predict_button:

            new_house = pd.DataFrame({
                "Square_Footage": [square_footage],
                "Num_Bedrooms": [num_bedrooms],
                "Num_Bathrooms": [num_bathrooms],
                "Year_Built": [year_built],
                "Lot_Size": [lot_size],
                "Garage_Size": [garage_size],
                "Neighborhood_Quality": [neighborhood_quality]
            })

            prediction = st.session_state["best_model"].predict(new_house)

            st.divider()

            st.subheader("Predicted House Price")

            st.success(f"₹ {prediction[0]:,.2f}")

            st.write("Input Details")

            st.dataframe(new_house, use_container_width=True)
