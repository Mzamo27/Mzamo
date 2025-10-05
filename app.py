import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Two-Pot System Final Exam", layout="wide")

# -------------------
# Sidebar - Load Data
# -------------------
st.sidebar.title("Upload Datasets")
pensions_file = st.sidebar.file_uploader("Upload Pension Dataset (CSV)", type="csv")
coverage_file = st.sidebar.file_uploader("Upload Coverage Dataset (CSV)", type="csv")

st.title("📊 Final Exam Dashboard - Two-Pot Retirement System")

if pensions_file and coverage_file:
    # Load datasets
    pensions_df = pd.read_csv(pensions_file)
    coverage_df = pd.read_csv(coverage_file)

    # Navigation tabs
    tab = st.sidebar.radio("Choose Section:", 
                           ["Overview", "Classification (Pensions)", "Forecasting (Coverage)", "Sentiment Analysis (Theory)"])

    # -------------------
    # Tab 1: Overview
    # -------------------
    if tab == "Overview":
        st.header("Dataset Overview")
        st.subheader("Pensions Dataset")
        st.write(pensions_df.head())
        st.subheader("Coverage Dataset")
        st.write(coverage_df.head())

    # -------------------
    # Tab 2: Classification
    # -------------------
    elif tab == "Classification (Pensions)":
        st.header("Classification of AtRisk Pension Plans")

        # Ensure funded_ratio exists
        if "funded_ratio" not in pensions_df.columns:
            pensions_df['funded_ratio'] = (pensions_df['assets'] / pensions_df['liabilities']) * 100
        pensions_df['AtRisk'] = (pensions_df['funded_ratio'] < 80).astype(int)

        # Features & Target
        X = pensions_df[['funded_ratio','assets','liabilities','benefits_paid','investment_return']].dropna()
        y = pensions_df.loc[X.index, 'AtRisk']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Models
        log_model = LogisticRegression(max_iter=1000)
        log_model.fit(X_train, y_train)
        y_pred_log = log_model.predict(X_test)

        rf_model = RandomForestClassifier(random_state=42)
        rf_model.fit(X_train, y_train)
        y_pred_rf = rf_model.predict(X_test)

        # Results
        st.subheader("Model Accuracy")
        st.write(f"**Logistic Regression:** {accuracy_score(y_test, y_pred_log)*100:.2f}%")
        st.write(f"**Random Forest:** {accuracy_score(y_test, y_pred_rf)*100:.2f}%")

        st.subheader("Classification Report (Random Forest)")
        st.text(classification_report(y_test, y_pred_rf))

        st.subheader("Confusion Matrix (Random Forest)")
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap='Blues', ax=ax)
        st.pyplot(fig)

    # -------------------
    # Tab 3: Forecasting
    # -------------------
    elif tab == "Forecasting (Coverage)":
        st.header("Forecasting Coverage with Prophet")

        # Preprocess coverage dataset
        coverage_df = coverage_df[['year','all']].dropna()
        coverage_df['year'] = pd.to_datetime(coverage_df['year'], format='%Y')
        coverage_df.rename(columns={'all':'coverage'}, inplace=True)

        cov_prophet = coverage_df.rename(columns={'year':'ds','coverage':'y'})
        model = Prophet()
        model.fit(cov_prophet)

        future = model.make_future_dataframe(periods=10, freq='Y')
        forecast = model.predict(future)

        # Plot forecast
        st.subheader("Forecast Plot")
        fig1 = model.plot(forecast)
        st.pyplot(fig1)

        st.subheader("Trend & Seasonality")
        fig2 = model.plot_components(forecast)
        st.pyplot(fig2)

    # -------------------
    # Tab 4: Sentiment (Theory)
    # -------------------
    elif tab == "Sentiment Analysis (Theory)":
        st.header("Sentiment Analysis of Employee Feedback (Theory)")
        st.markdown("""
        ### NLP Pipeline:
        1. **Preprocessing**: lowercase, remove stopwords, clean punctuation  
        2. **Tokenization**: split text into words  
        3. **Vectorization**: convert text into numbers (TF-IDF, embeddings)  
        4. **Model Training**: Naive Bayes / Logistic Regression / LSTMs  
        5. **Prediction**: classify feedback as **Positive, Neutral, or Negative**  

        ✅ In practice, this would let policymakers analyze how employees feel about the Two-Pot system.
        """)
else:
    st.info("👈 Please upload both datasets to start.")
