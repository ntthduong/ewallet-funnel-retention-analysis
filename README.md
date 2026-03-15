\# 💳 E-Wallet Funnel \& Retention Analysis



\*\*TL;DR:\*\* An end-to-end \*\*data analytics \& machine learning\*\* project simulating a real-world \*\*Fintech E-Wallet\*\*. It analyzes user onboarding funnels, identifies key drivers of repeat usage, and predicts \*\*30-day user retention\*\*.



\*\*🛠 Tech Stack \& Skills:\*\*  

`Python` `SQL` `Machine Learning (Scikit-learn)` `Funnel Analysis` `Cohort Analysis` `Predictive Modeling`



---



\## 🎯 The Business Problem



For an e-wallet, \*\*signups do not equal revenue — repeat transactions do\*\*.



This project aims to answer the question:



> \*\*Which early user behaviors make a newly activated customer more likely to return within 30 days?\*\*



---



\## 💡 Key Actionable Insights



\- \*\*Speed is the strongest predictor:\*\* Users who make their first transaction within \*\*3–7 days\*\* have a retention rate of around \*\*60%\*\*. If they wait beyond \*\*8 days\*\*, retention drops to just \*\*5.8%\*\*.

\- \*\*Product stickiness matters:\*\* First-time users paying \*\*Bills (42%)\*\* or doing \*\*Mobile Top-ups (39%)\*\* are about \*\*3x more likely\*\* to be retained than users whose first transaction is in \*\*E-commerce\*\* or \*\*Gaming (10–11%)\*\*.

\- \*\*Channel quality beats quantity:\*\* \*\*Paid Ads\*\* bring the most users but have the \*\*worst activation rate (20%)\*\*. \*\*Referrals\*\* drive the highest-quality users with \*\*82% activation\*\* and \*\*44% retention\*\*.



---



\## 🚀 Technical Workflow



Instead of doing basic EDA on random datasets, this project demonstrates a \*\*full business-driven workflow\*\*:



\### 1. Data Engineering (Synthetic Data)

Created a custom Python script (`generate\_data.py`) to generate a realistic dataset (\*\*25k users, 25k transactions\*\*) embedded with actual fintech business logic and onboarding funnel drop-offs.



\### 2. SQL Business Analysis

Wrote SQL queries to extract key business KPIs such as:

\- Activation rate

\- GMV

\- Monthly Active Users (MAU)

\- Merchant performance



\### 3. Exploratory Data Analysis (EDA)

Visualized funnel drop-offs (\*\*Signup → KYC → Bank Link → First Transaction\*\*) and identified early behavioral patterns linked to retention.



\### 4. Predictive Modeling (Machine Learning)

Built an ML pipeline to predict \*\*30-day retention\*\* using early-stage user features.



\- Used \*\*Out-of-Time (OOT) validation\*\*  

&nbsp; - \*\*Train:\*\* Jan–Sep  

&nbsp; - \*\*Test:\*\* Oct–Dec

\- Best model: \*\*Random Forest\*\*

&nbsp; - \*\*ROC-AUC:\*\* 0.91

&nbsp; - \*\*F1-score:\*\* 0.71



This confirmed that \*\*time-to-first-transaction\*\* is the \*\*#1 predictive feature\*\*.



---



\## 📂 Repository Guide



\### Where to find what you're looking for



\- \*\*📊 `notebooks/01\_exploratory\_data\_analysis.ipynb`\*\*  

&nbsp; Funnel, cohort, and behavioral analysis.



\- \*\*🤖 `notebooks/02\_retention\_modeling\_prototypes.ipynb`\*\*  

&nbsp; Data preparation, feature importance, and ML models (\*\*Random Forest, SVM, Logistic Regression\*\*).



\- \*\*💾 `sql/business\_queries.sql`\*\*  

&nbsp; SQL scripts for core business metrics.



\- \*\*⚙️ `scripts/generate\_data.py`\*\*  

&nbsp; Python script used to generate realistic mock data with business logic.

