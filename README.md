💳 E-Wallet Funnel \& Retention Analysis

An end-to-end data analytics \& machine learning project simulating a real-world Fintech E-Wallet. It analyzes user onboarding funnels, identifies key drivers for repeat usage, and predicts 30-day user retention.



🛠 Tech Stack \& Skills: Python SQL Machine Learning (Scikit-learn) Funnel Analysis Cohort Analysis Predictive Modeling



🎯 The Business Problem

For an e-wallet, signups don't equal revenue; repeat transactions do.

This project aims to answer: "Which early user behaviors make a newly activated customer more likely to return within 30 days?"

💡 Key Actionable Insights

Speed is the strongest predictor: Users who make their first transaction within 3-7 days have a ~60% retention rate. If they wait past 8 days, retention drops to 5.8%.

Product "Stickiness": First-time users paying Bills (42%) or Mobile Top-ups (39%) are 3x more likely to be retained than those buying E-commerce/Gaming (10-11%).

Channel Quality > Quantity: Paid Ads bring the most users but have the worst activation rate (20%). Referrals drive the highest quality users (82% activation, 44% retention).



🚀 Technical Workflow

Instead of basic EDA on random datasets, this project demonstrates a full business-driven workflow:

1\. Data Engineering (Synthetic Data): Created a custom Python script (generate\_data.py) to generate a realistic dataset (25k users, 25k transactions) embedded with actual fintech business logic and funnel drop-offs.

2\. SQL Business Analysis: Wrote SQL queries to extract KPIs: Activation rates, GMV, Monthly Active Users (MAU), and Merchant performance.

3\. Exploratory Data Analysis (EDA): Visualized funnel drop-offs (Signup → KYC → Bank Link → First Tx) and discovered early behavioral signals using Python.

4\. Predictive Modeling (Machine Learning):

Built an ML pipeline to predict 30-day retention using early-stage user features.

Used Out-of-Time (OOT) validation (Train: Jan-Sep, Test: Oct-Dec) for real-world reliability.

Best Model: Random Forest (ROC-AUC: 0.91, F1: 0.71), confirming Time-to-first-transaction as the #1 feature.



📂 Repository Guide

Where to find what you're looking for:

📊 notebooks/01\_exploratory\_data\_analysis.ipynb: Funnel, Cohort \& Behavioral analysis.

🤖 notebooks/02\_retention\_modeling\_prototypes.ipynb: Data prep, feature importance, and ML modeling (Random Forest, SVM, LR).

💾 sql/business\_queries.sql: SQL scripts for calculating core business metrics.

⚙️ scripts/generate\_data.py: Python script behind the realistic mock data generation.



