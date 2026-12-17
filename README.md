# House-Price-Prediction
A machine learning projects to predict house prices using python,pandas,numpy and Scikit-learn
# 🏠 House Price Prediction Using Machine Learning

## 📌 Project Overview
House Price Prediction is a Machine Learning project that predicts the estimated selling price of a house based on various property features such as bedrooms, bathrooms, living area, lot size, floors, waterfront, view, condition, and location.

The project uses Python, Pandas, Scikit-learn, and Streamlit to build an interactive web application that allows users to enter house details and receive an estimated price.

## 🎯 Objectives
- Analyze house price data.
- Perform data cleaning and preprocessing.
- Handle missing values.
- Convert categorical variables into numerical format.
- Train Machine Learning regression models.
- Predict house prices using property information.
- Develop and deploy an interactive web application.

## 📊 Dataset Description
The dataset contains information about residential properties, including:

- Date
- Price
- Bedrooms
- Bathrooms
- Square Feet of Living Area
- Square Feet of Lot
- Floors
- Waterfront
- View
- Condition
- Year Built
- Year Renovated
- Street
- City
- State ZIP
- Country

**Target Variable:** `price`

## 🤖 Machine Learning Algorithm
The project explores the following regression algorithms:

1. Linear Regression
2. Random Forest Regressor
3. Support Vector Regression (SVR)

The deployed Streamlit application currently uses the **Random Forest Regressor** to generate house price predictions.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- GitHub

## 📁 Project Structure

```text
House-Price-Prediction/
│
├── app.py
├── data.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/House-Price-Prediction.git
```

2. Navigate to the project folder:

```bash
cd House-Price-Prediction
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## 🌐 Web Application Features
- Interactive user interface.
- Input fields for house specifications.
- Automatic data preprocessing.
- Machine Learning-based price prediction.
- Instant estimated price display.

## 🚀 Deployment
The application is deployed using **Streamlit Community Cloud**, with source code and dataset hosted on GitHub.

## 📈 Expected Outcome
The system provides an estimated house price based on the property details entered by the user. It demonstrates how Machine Learning regression techniques can be applied to real-world property price prediction problems.

## 🔮 Future Enhancements
- Improve model performance through hyperparameter tuning.
- Add more property-related features.
- Compare multiple regression algorithms.
- Include model evaluation metrics such as MAE, MSE, RMSE, and R².
- Improve the user interface and visualization.
- Integrate a larger and more diverse housing dataset.

## 👩‍💻 Author
**Ashwani Kumari Singh**

## 📜 License
This project is intended for educational and academic purposes.
