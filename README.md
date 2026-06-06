# Employee Burnout Risk Prediction System

## 1. Project Overview & Business Problem
Employee burnout is a critical issue in modern workplaces, directly leading to decreased productivity, higher turnover rates, and increased healthcare costs. For HR departments, identifying employees at risk of burnout *before* it leads to attrition is a top priority. 

This project aims to build an **Employee Burnout Risk Prediction System** using machine learning. By analyzing behavioral, workload, and personal well-being factors, we predict an employee's continuous `burnout_risk_score` (0-100 scale). This allows HR to proactively implement targeted interventions and allocate wellness resources effectively.

---

## 2. Dataset Details
The dataset (`employee_data.csv`) contains historical records of employee work patterns and self-reported metrics.

**Data Dictionary:**
- `employee_id`: Unique identifier for the employee.
- `age`: Age of the employee in years.
- `years_experience`: Total years of professional experience.
- `weekly_work_hours`: Average hours worked per week.
- `meetings_per_week`: Number of meetings attended weekly.
- `emails_sent_per_day`: Average daily email volume.
- `projects_handled`: Number of concurrent projects.
- `remote_days_per_month`: Number of days worked remotely per month.
- `sleep_hours`: Average hours of sleep per night.
- `stress_level`: Self-reported stress level (scale 1-10).
- `exercise_hours_week`: Hours spent exercising per week.
- `sick_leaves_year`: Number of sick days taken in the past year.
- `productivity_score`: HR-assessed productivity score (0-100).
- **`burnout_risk_score`**: Target variable representing the risk of burnout.

---

## 3. EDA Findings
During the Exploratory Data Analysis (EDA) phase, several key insights were discovered:
- **Strongest Positive Correlations:** `stress_level`, `weekly_work_hours`, and `emails_sent_per_day` showed a high positive correlation with burnout. As these increase, the risk of burnout increases significantly.
- **Strongest Negative Correlations:** `productivity_score`, `exercise_hours_week`, and `sleep_hours` were negatively correlated with burnout, acting as protective factors.
- **Distributions:** The target variable `burnout_risk_score` is heavily right-skewed, meaning the majority of the workforce has a low burnout risk, with a smaller fraction experiencing severe burnout.

---

## 4. Methodology
1. **Preprocessing:** 
   - Missing numerical values were imputed using the column median.
   - The non-predictive `employee_id` feature was dropped.
   - The dataset was split into training (80%) and testing (20%) sets.
   - Features were scaled using `StandardScaler` to ensure the linear regression coefficients were comparable (mean=0, variance=1).
2. **Model Selection:** As per strict project constraints, a `LinearRegression` model from `scikit-learn` was implemented. No complex ensemble models were used, prioritizing absolute interpretability.

---

## 5. Model Performance
The Linear Regression model was evaluated on the 20% test holdout set:

| Metric | Value | Interpretation in Context |
| :--- | :--- | :--- |
| **R² Score** | `0.6147` | The model explains **~61.5%** of the variance in burnout scores. A solid baseline for a linear model on human behavioral data. |
| **MAE** | `4.6492` | On average, predictions deviate by **~4.65 points** on the burnout scale. |
| **RMSE** | `5.8325` | Penalizes larger prediction errors; an RMSE of ~5.8 indicates the model rarely makes massive miscalculations. |
| **MSE** | `34.0182` | The mean of the squared prediction errors. |

---

## 6. Business Insights & Actionable Recommendations (CRITICAL)

By analyzing the standardized model coefficients, we derived the following business insights:

- **Which factors have the strongest impact on burnout?**
  1. **Stress Level (Coefficient: +3.32)**
  2. **Weekly Work Hours (Coefficient: +3.30)**
  3. **Productivity Score (Coefficient: -3.65)**
  4. **Exercise Hours per Week (Coefficient: -3.02)**

- **What employee behaviors increase burnout risk?**
  Working excessive hours, managing too many concurrent projects (+1.79 coefficient), and high digital communication overhead (emails sent +2.69) actively drive up burnout. A lack of sleep and exercise drastically compounds these risks.

- **What specific actions should HR take?**
  1. **Cap Maximum Hours:** Implement strict alerts for employees exceeding 50+ hours a week.
  2. **Wellness & Fitness Programs:** Subsidize gym memberships or schedule mandatory physical activity breaks, as exercise is the second strongest protective factor.
  3. **Digital Detox:** Reduce the daily email and meeting burden. 

- **Which profile of employees appears most vulnerable?**
  The most vulnerable employees are highly stressed individuals working long hours with minimal sleep or exercise, heavily burdened by internal communications (emails/meetings), resulting in declining productivity scores.

---

## 7. Scenario Simulation Results
To quantify the impact of HR interventions, we simulated three hypothetical scenarios across the entire workforce.

**Baseline Average Burnout Score:** `6.5471`

| Scenario | Intervention | New Average Score | Percentage Change |
| :--- | :--- | :--- | :--- |
| **Scenario 1** | Reduce `weekly_work_hours` by 10% | `5.2090` | **-20.44%** |
| **Scenario 2** | Increase `sleep_hours` by 1 hour | `4.9647` | **-24.17%** |
| **Scenario 3** | Increase `exercise_hours_week` by 3 hours | `3.4166` | **-47.82%** |

*Conclusion:* While reducing work hours is beneficial, heavily promoting physical well-being (Scenario 3) yields the most dramatic reduction in company-wide burnout risk.

---

## 8. Instructions to Run

### Prerequisites
Ensure you have Python 3.8+ installed. 

### 1. Clone the repository
```bash
git clone https://github.com/Dhanya7230/Employee-Burnout-Risk-Prediction-System.git
cd Employee-Burnout-Risk-Prediction-System
```

### 2. Install required dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 3. Run the complete pipeline
Execute the Python script. This will automatically perform EDA (saving charts to `plots/`), preprocess the data, train the model, evaluate metrics, and run scenario simulations.
```bash
python burnout_prediction.py
```
