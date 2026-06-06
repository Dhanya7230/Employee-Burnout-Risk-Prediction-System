import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def create_plots_dir():
    """Create a directory for storing plots if it doesn't exist."""
    if not os.path.exists("plots"):
        os.makedirs("plots")

def load_data(filepath="employee_data.csv"):
    """Load the dataset from the specified file path."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def eda(df):
    """
    Phase 1 - Exploratory Data Analysis (EDA)
    Generates standard visualizations and outputs statistical summaries.
    """
    create_plots_dir()
    print("Running Exploratory Data Analysis...")
    
    # 1. Statistical summaries
    print("\n--- Statistical Summaries ---")
    print(df.describe())
    print("\n")
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap of Employee Data")
    plt.tight_layout()
    plt.savefig("plots/correlation_heatmap.png")
    plt.close()
    
    # 3. Histograms for distributions
    df.hist(bins=20, figsize=(15, 12), color='skyblue', edgecolor='black')
    plt.suptitle("Feature Distributions", fontsize=16)
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.savefig("plots/histograms.png")
    plt.close()
    
    # 4. Box Plots for outliers
    plt.figure(figsize=(15, 8))
    # Exclude employee_id as it's just an identifier, and target variable
    cols_to_plot = [c for c in df.columns if c not in ['employee_id', 'burnout_risk_score']]
    sns.boxplot(data=df[cols_to_plot], palette="Set2")
    plt.title("Box Plots for Feature Outlier Detection", fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/boxplots.png")
    plt.close()
    
    # 5. Scatter plots for key features vs target
    key_features = ['stress_level', 'weekly_work_hours', 'sleep_hours', 'exercise_hours_week']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for i, feature in enumerate(key_features):
        if feature in df.columns:
            ax = axes[i//2, i%2]
            sns.scatterplot(x=df[feature], y=df['burnout_risk_score'], ax=ax, alpha=0.6)
            ax.set_title(f"{feature} vs Burnout Risk Score")
            ax.set_xlabel(feature)
            ax.set_ylabel("Burnout Risk Score")
    plt.tight_layout()
    plt.savefig("plots/scatter_plots.png")
    plt.close()
    print("EDA completed. Plots saved to 'plots/' directory.\n")

def preprocess_data(df):
    """
    Phase 2 - Preprocessing
    Handles missing values, drops employee_id, splits data, and scales features.
    """
    print("Preprocessing data...")
    df_clean = df.copy()
    
    # Handle missing values (impute logically using median for numeric columns)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
    
    # Drop the employee_id column as it holds no predictive power
    if 'employee_id' in df_clean.columns:
        df_clean = df_clean.drop(columns=['employee_id'])
        
    # Separate features and target
    X = df_clean.drop(columns=['burnout_risk_score'])
    y = df_clean['burnout_risk_score']
    
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Preprocessing completed.\n")
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, scaler, X

def train_model(X_train, y_train, feature_names):
    """
    Phase 3 - Model Development
    Trains a Linear Regression model and extracts coefficients.
    """
    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print("\n--- Model Coefficients ---")
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': model.coef_})
    coef_df = coef_df.sort_values(by='Coefficient', ascending=False)
    print(coef_df.to_string(index=False))
    print(f"Intercept: {model.intercept_:.4f}\n")
    
    return model

def evaluate_model(model, X_test, y_test):
    """
    Phase 4 - Evaluation
    Predicts on the test set and calculates evaluation metrics.
    """
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Mean Absolute Error (MAE):     {mae:.4f}")
    print(f"Mean Squared Error (MSE):      {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R-squared (R2) Score:          {r2:.4f}\n")

def run_simulations(model, scaler, original_X):
    """
    Bonus Phase - Scenario Simulations
    Runs simulations to predict the impact of various HR interventions.
    """
    print("Running Scenario Simulations...")
    # Baseline average burnout risk on the entire dataset
    baseline_pred = model.predict(scaler.transform(original_X))
    baseline_avg = np.mean(baseline_pred)
    
    print(f"\n--- Scenario Simulations Results ---")
    print(f"Baseline Average Burnout Risk Score: {baseline_avg:.4f}\n")
    
    # Scenario 1: Reduce weekly_work_hours by 10%
    X_scen1 = original_X.copy()
    X_scen1['weekly_work_hours'] = X_scen1['weekly_work_hours'] * 0.90
    pred_scen1 = model.predict(scaler.transform(X_scen1))
    avg_scen1 = np.mean(pred_scen1)
    pct_change1 = ((avg_scen1 - baseline_avg) / baseline_avg) * 100
    
    print(f"Scenario 1: Reduce weekly_work_hours by 10%")
    print(f"  New Average Score: {avg_scen1:.4f}")
    print(f"  Percentage Change: {pct_change1:.2f}%\n")
    
    # Scenario 2: Increase sleep_hours by 1
    X_scen2 = original_X.copy()
    X_scen2['sleep_hours'] = X_scen2['sleep_hours'] + 1
    pred_scen2 = model.predict(scaler.transform(X_scen2))
    avg_scen2 = np.mean(pred_scen2)
    pct_change2 = ((avg_scen2 - baseline_avg) / baseline_avg) * 100
    
    print(f"Scenario 2: Increase sleep_hours by 1")
    print(f"  New Average Score: {avg_scen2:.4f}")
    print(f"  Percentage Change: {pct_change2:.2f}%\n")
    
    # Scenario 3: Increase exercise_hours_week by 3
    X_scen3 = original_X.copy()
    X_scen3['exercise_hours_week'] = X_scen3['exercise_hours_week'] + 3
    pred_scen3 = model.predict(scaler.transform(X_scen3))
    avg_scen3 = np.mean(pred_scen3)
    pct_change3 = ((avg_scen3 - baseline_avg) / baseline_avg) * 100
    
    print(f"Scenario 3: Increase exercise_hours_week by 3")
    print(f"  New Average Score: {avg_scen3:.4f}")
    print(f"  Percentage Change: {pct_change3:.2f}%\n")

def main():
    # Execute the entire pipeline end-to-end
    df = load_data()
    eda(df)
    X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler, original_X = preprocess_data(df)
    model = train_model(X_train_scaled, y_train, feature_names)
    evaluate_model(model, X_test_scaled, y_test)
    run_simulations(model, scaler, original_X)

if __name__ == "__main__":
    main()
