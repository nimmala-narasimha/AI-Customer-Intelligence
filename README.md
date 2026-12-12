**# AI Customer Intelligence**

**### Customer Churn Prediction \& Retention Analytics**



An end-to-end machine learning project that analyzes customer behavior, predicts customer churn, and supports data-driven customer retention strategies.



\## Project Overview

AI Customer Intelligence uses customer data to identify churn patterns, estimate churn risk, and recommend retention actions through an interactive Streamlit dashboard.



\## Key Features

\- Customer data cleaning and preprocessing

\- Exploratory Data Analysis using Python

\- SQL-based customer analytics

\- Customer churn prediction using Machine Learning

\- Customer risk segmentation

\- Interactive Streamlit dashboard

\- Individual customer churn prediction

\- Retention recommendations



\## Technologies Used

\- Python

\- Pandas

\- NumPy

\- SQL

\- Scikit-learn

\- Streamlit

\- Plotly

\- Joblib



\## Dataset

IBM Telco Customer Churn Dataset.



\- Total customers: 7,032

\- Target variable: Churn



\## Model Performance



| Metric | Score |

|---|---:|

| Accuracy | 77% |

| Churn Precision | 55% |

| Churn Recall | 67% |

| Churn F1-score | 61% |



\## Project Structure

```text

AI-Customer-Intelligence/

├── app.py

├── data/

│   └── customers.csv

├── models/

│   ├── churn\_model.pkl

│   ├── model\_columns.pkl

│   ├── ibm\_churn\_model.pkl

│   └── ibm\_model\_columns.pkl

├── src/

│   ├── data\_analysis.py

│   ├── inspect\_ibm\_data.py

│   ├── prepare\_data.py

│   ├── sql\_analysis.py

│   └── train\_ibm\_model.py

├── evaluate\_models.py

└── README.md

```



\## How to Run



Install dependencies:



```bash

pip install pandas numpy scikit-learn streamlit plotly joblib

```



Launch the dashboard:



```bash

python -m streamlit run app.py

```



\## Project Goal

To demonstrate practical skills in data analytics, SQL, machine learning, predictive modeling, and dashboard development.



\## Author

BTech Computer Science and Engineering – Artificial Intelligence



