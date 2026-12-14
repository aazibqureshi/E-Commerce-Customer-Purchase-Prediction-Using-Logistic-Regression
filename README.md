# 🛒 E-Commerce Customer Purchase Prediction using Logistic Regression

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO_NAME/blob/main/Ecommerce_Purchase_Prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

A supervised machine learning project (binary classification) that predicts whether a customer will make a purchase during a website session, based on browsing behaviour, shopping cart details and customer information.

> Project Brief 01, Sapphire IQ | Company scenario: ShopSmart (e-commerce)

---

## 📌 Business Problem

ShopSmart collects customer and browsing data but cannot easily identify which visitors are likely to buy and which will leave without purchasing. The goal is to build a Logistic Regression model that:

- Identifies customers who are more likely to purchase
- Explains how browsing behaviour relates to purchasing decisions
- Helps marketing teams target the right customers for campaigns
- Supports data-driven decisions to improve sales conversion

**Target variable:** `Purchase` → `0` = No Purchase, `1` = Purchase

---

## 📂 Dataset

| Property | Details |
|---|---|
| Records | 10,000 customers |
| Columns | 19 (18 features + target) |
| Target balance | ~65% Purchase, ~35% No Purchase |
| Data issues | Missing values (11 columns), outliers, categorical variables |

**Features:** Age, Gender, Device_Type, Traffic_Source, Membership_Type, Payment_Method, Session_Duration_Min, Pages_Viewed, Products_Viewed, Cart_Items, Cart_Value_INR, Discount_Percent, Previous_Orders, Days_Since_Last_Visit, Email_Open_Rate, Customer_Rating, Returns_Last_Year

---

## 🔧 Project Workflow

1. **Exploratory Data Analysis:** target distribution, histograms, boxplots, categorical vs purchase, correlation heatmap
2. **Missing value treatment:** median for numerical columns, mode for categorical columns
3. **Outlier handling:** IQR capping (winsorization), so no rows are lost
4. **Categorical encoding:** One-Hot Encoding (`drop_first=True`)
5. **Train-test split:** 80/20, stratified
6. **Feature scaling:** `StandardScaler` (fit on train data only to avoid data leakage)
7. **Model building:** Logistic Regression
8. **Evaluation:** Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC
9. **Prediction** for a new customer
10. **Business insights** from model coefficients

---

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | 0.704 |
| Precision | 0.727 |
| Recall | 0.869 |
| F1-score | 0.792 |
| ROC-AUC | 0.741 |

Train accuracy (70.1%) and test accuracy (70.4%) are nearly equal, so the model is **not overfitting**.

**Confusion matrix (test set, 2,000 customers):** TN = 282 | FP = 422 | FN = 170 | TP = 1126

### Handling class imbalance (bonus)

| Metric | Default | `class_weight='balanced'` |
|---|---|---|
| Accuracy | 0.704 | 0.671 |
| Precision | 0.727 | 0.796 |
| Recall | 0.869 | 0.662 |
| F1-score | 0.792 | 0.723 |
| ROC-AUC | 0.741 | 0.741 |
| Recall (No Purchase class) | 0.401 | 0.688 |

The default model is strong at finding buyers but weak at spotting non-buyers. Balancing the classes catches far more non-buyers at the cost of some overall accuracy. Which one to use depends on the business goal.

---

## 💡 Key Business Insights

- **Strongest positive drivers:** `Cart_Items`, `Cart_Value_INR`, `Session_Duration_Min`, `Pages_Viewed`, `Products_Viewed`
- **Negative drivers:** `Days_Since_Last_Visit` (longer gap → lower chance) and `Returns_Last_Year`
- **Premium members** convert at ~72% vs ~61% for new members
- **Email traffic** converts best (~70%) compared with Organic, Social Media and Referral (~63–64%)
- **Gender and payment method** have almost no effect on purchase

**Recommendations**
- Send cart-reminder emails and targeted offers to customers with filled carts but low engagement
- Re-engage customers who have not visited recently
- Invest more in email campaigns and membership upgrade offers

---

## 🚀 How to Run

**Option 1: Google Colab (easiest)**
1. Click the **Open in Colab** badge above
2. Upload `Ecommerce_Purchase_Prediction_DataSet.csv` in the Colab Files panel
3. Go to **Runtime → Run all**

**Option 2: Locally**
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
pip install -r requirements.txt
jupyter notebook Ecommerce_Purchase_Prediction.ipynb
```

---

## 📁 Repository Structure

```
├── Ecommerce_Purchase_Prediction.ipynb       # Complete project notebook
├── Ecommerce_Purchase_Prediction_DataSet.csv # Dataset
├── requirements.txt                          # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn

---

## 🔮 Future Improvements

- Hyperparameter tuning (regularization strength `C`) and cross-validation
- Decision threshold tuning based on business cost of false positives/negatives
- Compare with Random Forest and XGBoost
- Deploy as a simple Streamlit app for live predictions

---

## 👤 Author

**Mohammed Aazib Qureshi**
Aspiring AI / Full Stack AI Engineer

🔗 [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE) · 💻 [GitHub](https://github.com/YOUR_USERNAME)
