# 📊 AI Customer Intelligence
### Customer Churn Prediction & Retention Analytics

An end-to-end Machine Learning and Business Intelligence project that analyzes customer behavior, predicts churn risk, and supports data-driven customer retention decisions.

## 🚀 Project Overview

AI Customer Intelligence combines data analytics, SQL, Machine Learning, and an interactive Streamlit dashboard to explore customer churn patterns and generate individual churn predictions.

## ✨ Key Features
## 📸 Dashboard Preview

### Executive Overview
![Executive Overview](screenshots/executive-overview.png)

### Customer Analytics
![Customer Analytics](screenshots/customer-analytics.png)

### AI Churn Prediction
![AI Churn Prediction](screenshots/ai-churn-prediction.png)

### Customer Risk Intelligence
![Customer Risk Intelligence](screenshots/customer-risk-intelligence.png)

### Retention Strategy
![Retention Strategy](screenshots/retention-strategy.png)

### Model Performance
![Model Performance](screenshots/model-performance.png)
- Executive Overview dashboard
- Customer Analytics and churn trends
- AI-powered customer churn prediction
- Customer Risk Intelligence
- Retention Strategy insights
- Model Performance evaluation

## 🛠️ Tech Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Database:** SQL
- **Machine Learning:** Scikit-learn, Random Forest
- **Visualization:** Plotly
- **Dashboard:** Streamlit
- **Model Storage:** Joblib

## 📂 Project Structure

```text
AI-Customer-Intelligence/
├── app.py
├── data/
│   ├── customers.csv
│   ├── ibm_customers_cleaned.csv
│   └── raw/
├── models/
│   ├── ibm_churn_model.pkl
│   └── ibm_model_columns.pkl
├── src/
├── requirements.txt
└── README.md
```

## 🤖 Machine Learning

The project uses a Random Forest classifier trained on the IBM Telco Customer Churn dataset.

The model analyzes customer information such as:
- Customer tenure
- Monthly and total charges
- Contract type
- Internet services
- Payment method
- Customer demographics

## 📊 Model Evaluation

The current test-set confusion matrix is:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 831 | 202 |
| Actual Churn | 124 | 250 |

Accuracy: **76.83%**

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/nimmala-narasimha/AI-Customer-Intelligence.git
cd AI-Customer-Intelligence
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
python -m streamlit run app.py
```

## 📁 Dataset

IBM Telco Customer Churn dataset. The project uses customer subscription and service information for churn analysis and prediction.

## 🎯 Project Goals

- Understand customer churn behavior.
- Identify important churn patterns.
- Predict customer churn risk.
- Support data-driven retention strategies.
- Demonstrate practical Python, SQL, ML, and dashboard development skills.

## 👨‍💻 Author

**Narasimha Nimmala**

B.Tech – Computer Science and Engineering (Artificial Intelligence)

GitHub: [nimmala-narasimha](https://github.com/nimmala-narasimha)

---

*Developed as a Machine Learning and Business Intelligence portfolio project.*