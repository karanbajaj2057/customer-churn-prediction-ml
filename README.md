# 🚀 Customer Churn Prediction ML Project

## 📌 Overview
This project builds a machine learning model to predict whether a customer is likely to churn (leave a service) or not. It uses customer data such as tenure, billing, and service usage to identify churn patterns and help businesses take proactive retention actions.

---

## 🎯 Objective
- Predict customer churn using machine learning
- Analyze customer behavior
- Provide business insights to reduce churn
- Build a complete end-to-end ML pipeline

---

## 🧠 What is Customer Churn?
Customer churn refers to when a customer stops using a company’s product or service.

👉 Example:
- Cancelling a subscription
- Switching to another provider

---

## 💡 Why This Project Matters
- Helps companies reduce revenue loss 💰  
- Improves customer retention  
- Enables targeted marketing strategies  
- Widely used in Telecom, SaaS, OTT, FinTech  

---

## 🛠️ Tech Stack

- **Language:** Python  
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn  
- **Model:** Random Forest Classifier  
- **Tools:** Jupyter Notebook, GitHub  

---

## 📂 Project Structure


Customer-Churn-Prediction/
│
├── data/
│ └── customers.csv
│
├── notebooks/
│ └── eda.ipynb
│
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── predict.py
│ └── utils.py
│
├── models/
│ └── model.pkl
│
├── outputs/
│ ├── confusion_matrix.png
│ └── feature_importance.png
│
├── requirements.txt
├── main.py
└── README.md


---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

git clone https://github.com/karanbajaj2057/customer-churn-prediction-ml.git

cd customer-churn-prediction-ml


### 2️⃣ Create Virtual Environment

python -m venv venv
venv\Scripts\activate


### 3️⃣ Install Dependencies

pip install -r requirements.txt


---

## ▶️ Run the Project


python main.py


---

## 📊 Output

After running the project, you will get:

- 📈 Model Accuracy & Classification Report  
- 🧾 Confusion Matrix (saved as image)  
- 📊 Feature Importance Graph  
- 💾 Trained Model (`model.pkl`)  

---

## 🧪 Sample Prediction

The model predicts whether a customer will:

- `0 → No Churn`  
- `1 → Churn`  

---

## 📉 Key Insights

- Customers with **low tenure** are more likely to churn  
- **High monthly charges** increase churn probability  
- **Month-to-month contracts** have higher churn rates  
- Long-term contracts reduce churn  

---

## 🚀 Future Improvements

- Use advanced models (XGBoost, LightGBM)  
- Deploy using FastAPI  
- Build dashboard using Streamlit  
- Real-time churn prediction system  

---

## 📸 Screenshots

Add these images in your repo:

- confusion_matrix.png  
- feature_importance.png  
- EDA visualizations  

---

## 📌 Use Cases

- Telecom companies  
- Subscription platforms (Netflix, Spotify)  
- SaaS businesses  
- E-commerce retention systems  

---

## 👨‍💻 Author

Karanbir singh

---

## ⭐ Support

If you like this project:
- ⭐ Star this repo  
- 🍴 Fork it  
- 📢 Share it  

---

## 📢 License

This project is for educational purposes.