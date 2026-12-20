# Hotel-Reservation-Analysis
# 🏨 StayWise — Hotel Reservation Intelligence System

An end-to-end data analysis and machine learning project to analyze hotel reservation patterns, understand booking cancellations, and predict the probability of reservation cancellation using historical hotel booking data.

StayWise transforms hotel reservation data into actionable business insights through Exploratory Data Analysis (EDA), machine learning, and an interactive Streamlit dashboard.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---

## 🌐 Live Application

**Access StayWise:** [[Open StayWise Dashboard](YOUR_STREAMLIT_APP_URL)](https://hotel-reservation-analysis-vvtnvw4qnd9jvh3renaryc.streamlit.app/).

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Business Problems](#-business-problems)
3. [Project Objectives](#-project-objectives)
4. [Dataset Description](#-dataset-description)
5. [Project Workflow](#-project-workflow)
6. [Data Preparation](#-data-preparation)
7. [Exploratory Data Analysis](#-exploratory-data-analysis-eda)
8. [Machine Learning Modeling](#-machine-learning-modeling)
9. [Model Evaluation](#-model-evaluation)
10. [Feature Importance](#-feature-importance)
11. [StayWise Dashboard](#-staywise-dashboard)
12. [Technologies Used](#-technologies-used)
13. [Project Structure](#-project-structure)
14. [Installation and Setup](#-installation-and-setup)
15. [How to Use](#-how-to-use)
16. [Key Findings](#-key-findings)
17. [Limitations](#-limitations)
18. [Future Improvements](#-future-improvements)
19. [Author](#-author)

---

## 📖 Project Overview

Hotel reservation cancellations are an important challenge in the hospitality industry. When customers cancel their reservations, hotels may experience revenue losses, inefficient room allocation, and difficulties in managing operational capacity.

This project uses the **Hotel Booking Demand Dataset** to explore reservation behavior and identify patterns associated with booking cancellations.

The project analyzes two types of hotels:

- City Hotel
- Resort Hotel

The analysis is then extended into a machine learning classification task to predict whether a hotel reservation is likely to be canceled.

The final result is an interactive web application called **StayWise**, developed using Streamlit. It provides reservation analytics, business insights, cancellation predictions, model information, and prediction history in one dashboard.

---

## 🎯 Business Problems

This project focuses on three main business questions:

### 1. Booking Strategy Effectiveness

How are deposit types, booking changes, and previous cancellation histories associated with hotel reservation cancellation outcomes?

The analysis aims to identify booking conditions and customer histories that are associated with higher cancellation rates.

### 2. Guest Characteristics and Booking Behavior

How do new and repeated guests differ in their reservation behavior, including length of stay, special requests, and cancellation rates?

This analysis helps understand differences in booking patterns between guest groups.

### 3. Room Allocation Optimization

How often do the reserved room types differ from the assigned room types, and how are these differences associated with booking cancellations and reservation changes?

This analysis provides insights into room allocation patterns and their relationship with reservation outcomes.

---

## 🎯 Project Objectives

The main objectives of this project are:

- Analyze historical hotel reservation data to identify booking patterns.
- Compare reservation and cancellation behavior between City Hotel and Resort Hotel.
- Investigate factors associated with hotel reservation cancellations.
- Understand differences in booking behavior between new and repeated guests.
- Analyze room allocation differences between reserved and assigned room types.
- Build machine learning models to predict reservation cancellation.
- Evaluate and select the best-performing classification model.
- Develop an interactive dashboard to present analytical results and predictions.

---

## 📊 Dataset Description

The project uses the **Hotel Booking Demand Dataset**, which contains historical reservation records from City Hotel and Resort Hotel.

The original dataset consists of:

| Description | Value |
|---|---:|
| Total Records | 119,390 |
| Total Features | 32 |
| Target Variable | `is_canceled` |
| Hotel Types | City Hotel and Resort Hotel |

### Target Variable

The target variable is `is_canceled`.

| Value | Meaning |
|---|---|
| 0 | Reservation was not canceled |
| 1 | Reservation was canceled |

### Selected Features for Analysis

The project uses relevant variables from the original dataset for EDA and machine learning.

| Feature | Description |
|---|---|
| `hotel` | Type of hotel |
| `deposit_type` | Deposit policy of the reservation |
| `booking_changes` | Number of changes made to the booking |
| `previous_cancellations` | Number of previous canceled bookings |
| `is_canceled` | Reservation cancellation status |
| `is_repeated_guest` | Indicates whether the guest has stayed before |
| `stays_in_weekend_nights` | Number of weekend nights |
| `stays_in_week_nights` | Number of weekday nights |
| `total_of_special_requests` | Number of special requests |
| `reserved_room_type` | Initially reserved room type |
| `assigned_room_type` | Room type actually assigned |

Additional variables, particularly `lead_time`, are used in the machine learning model.

---

## 🔄 Project Workflow

This project follows the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** methodology.

The workflow consists of six main stages:

### 1. Business Understanding

Identifying hotel reservation problems and defining the three main business questions related to cancellation patterns, guest behavior, and room allocation.

### 2. Data Understanding

- Loading the original hotel booking dataset.
- Examining dataset dimensions and feature types.
- Identifying numerical and categorical variables.
- Understanding the target variable distribution.
- Checking missing values, duplicates, and data characteristics.

### 3. Data Preparation

- Selecting relevant columns for analysis.
- Handling missing values where necessary.
- Examining duplicate records.
- Preparing analytical datasets.
- Preparing features and target variables for machine learning.
- Applying preprocessing techniques to numerical and categorical features.

### 4. Modeling

Building and comparing several machine learning classification algorithms to predict reservation cancellation.

### 5. Evaluation

Evaluating model performance using classification metrics, including accuracy, precision, recall, and F1-score.

### 6. Deployment

Developing an interactive Streamlit application to present analytical insights and allow users to make cancellation predictions.

---

## 🧹 Data Preparation

Data preparation was conducted before performing EDA and machine learning.

### Data Cleaning and Selection

The original dataset contains 119,390 records and 32 columns.

Relevant columns were selected based on the three business questions and the requirements of the machine learning model.

### Duplicate Examination

During the examination of selected analytical features, 109,263 duplicate feature combinations were identified.

However, these records were not automatically removed because identical feature values do not necessarily represent identical hotel reservations.

Multiple bookings can share the same characteristics while having different reservation outcomes.

Therefore, the records were retained for analysis.

For machine learning, a group-based data splitting strategy was applied to prevent identical predictor feature combinations from being distributed across training and testing datasets.

### Feature and Target Separation

The target variable is:

`is_canceled`

The machine learning model uses the following nine predictor features:

- `hotel`
- `lead_time`
- `deposit_type`
- `previous_cancellations`
- `is_repeated_guest`
- `stays_in_weekend_nights`
- `stays_in_week_nights`
- `total_of_special_requests`
- `reserved_room_type`

### Data Preprocessing

The preprocessing pipeline includes:

- Numerical feature preprocessing.
- Categorical feature encoding.
- Integration of preprocessing and classification into a machine learning pipeline.

The preprocessing steps are applied consistently during model training and prediction.

---

## 📈 Exploratory Data Analysis (EDA)

EDA was performed to understand reservation patterns and answer the three business questions.

### 1. General Reservation Overview

The dataset contains 119,390 hotel reservations.

| Reservation Status | Total | Percentage |
|---|---:|---:|
| Not Canceled | 75,166 | 62.96% |
| Canceled | 44,224 | 37.04% |
| **Total** | **119,390** | **100%** |

The overall cancellation rate is approximately **37.04%**.

### 2. Booking Strategy Effectiveness

The analysis examines the relationship between deposit policies, booking changes, previous cancellations, and reservation outcomes.

Some important findings:

- Reservations with a `Non Refund` deposit type have a very high cancellation rate of approximately 99.36%.
- Reservations with `No Deposit` have a cancellation rate of approximately 28.38%.
- Reservations with a refundable deposit have a cancellation rate of approximately 22.22%.
- Guests with previous cancellation records show a substantially higher cancellation rate than guests without previous cancellations.

These findings indicate that deposit policies and previous cancellation history are associated with reservation outcomes.

**Note:** A high cancellation percentage in a particular category should also be interpreted alongside the number of reservations in that category.

### 3. Guest Characteristics and Booking Behavior

The analysis compares new guests and repeated guests.

| Metric | New Guests | Repeated Guests |
|---|---:|---:|
| Total Reservations | 115,580 | 3,810 |
| Cancellation Rate | 37.79% | 14.49% |
| Average Length of Stay | 3.48 nights | 1.93 nights |
| Average Special Requests | 0.569 | 0.628 |

Key observations:

- New guests account for the majority of hotel reservations.
- Repeated guests have a lower cancellation rate than new guests.
- New guests tend to have longer average stays.
- Repeated guests make slightly more special requests on average.

These differences suggest that guest booking behavior varies depending on previous hotel experience.

### 4. Room Allocation Optimization

The analysis compares the initially reserved room type with the room type actually assigned.

A room allocation mismatch occurs when:

`reserved_room_type != assigned_room_type`

The results show:

| Hotel Type | Different Room Type | Mismatch Percentage |
|---|---:|---:|
| City Hotel | 7,192 | 9.07% |
| Resort Hotel | 7,725 | 19.28% |

The Resort Hotel has a higher proportion of room allocation differences than the City Hotel.

The analysis also examines cancellation rates among reservations with matching and different room allocations.

| Hotel Type | Same Room Type | Different Room Type |
|---|---:|---:|
| City Hotel | 45.31% | 5.81% |
| Resort Hotel | 33.21% | 4.97% |

An interesting observation is that reservations with different assigned room types have lower cancellation rates in this dataset.

However, this relationship does not establish that room allocation differences directly reduce cancellations. Other booking characteristics may influence the results.

---

## 🤖 Machine Learning Modeling

After completing the EDA, machine learning was applied to predict hotel reservation cancellations.

### Problem Type

**Binary Classification**

The model predicts one of two possible outcomes:

- 0 — Not Canceled
- 1 — Canceled

### Algorithms Evaluated

Three classification approaches were explored:

1. Decision Tree Classifier
2. Tuned Decision Tree Classifier
3. Tuned Random Forest Classifier

### Data Splitting Strategy

A group-based splitting strategy was used to prevent identical predictor feature combinations from appearing in both training and testing datasets.

The implementation uses:

- `GroupShuffleSplit`
- `hash_pandas_object`
- 80% training data
- 20% testing data

The resulting split:

| Dataset | Records |
|---|---:|
| Training Set | 94,303 |
| Testing Set | 25,087 |
| Total | 119,390 |

No identical predictor feature groups were shared between the training and testing datasets.

This approach provides a more conservative evaluation than a standard random split when identical feature combinations occur frequently.

### Model Tuning

The Decision Tree model was tuned using parameter combinations involving:

- `class_weight`
- `max_depth`
- `min_samples_leaf`

The best Decision Tree configuration was:

```python
{
    'classifier__class_weight': 'balanced',
    'classifier__max_depth': 8,
    'classifier__min_samples_leaf': 30
}
```

The Random Forest model was also tuned to improve classification performance.

---

## 📊 Model Evaluation

The models were evaluated using the testing dataset.

### Evaluation Metrics

The following metrics were used:

- **Accuracy:** Measures the proportion of correct predictions.
- **Precision:** Measures how many predicted cancellations were actually canceled.
- **Recall:** Measures how many actual cancellations were correctly identified.
- **F1-Score:** Represents the harmonic mean of precision and recall.

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 77.25% | 98.01% | 38.58% | 55.36% |
| Tuned Decision Tree | 73.93% | 64.76% | 62.95% | 63.84% |
| Tuned Random Forest | **75.83%** | **69.14%** | 61.25% | **64.96%** |

### Best Model: Random Forest

The tuned Random Forest model achieved the highest F1-score among the evaluated models.

Therefore, the Random Forest model was selected as the final model for the StayWise application.

The model provides a balance between identifying canceled reservations and limiting incorrect cancellation predictions.

Although the tuned Decision Tree achieved slightly higher recall, Random Forest provided the strongest overall F1-score.

---

## 🔍 Feature Importance

Feature importance was examined to understand which variables contribute most to the Random Forest model's predictions.

The most influential features include:

1. `deposit_type`
2. `lead_time`
3. `total_of_special_requests`
4. `previous_cancellations`
5. `hotel`

Other features include:

- `stays_in_week_nights`
- `reserved_room_type`
- `stays_in_weekend_nights`
- `is_repeated_guest`

The deposit type and lead time appear to have the strongest relative importance in the fitted model.

Feature importance describes the model's internal use of variables. It does not demonstrate that a feature directly causes a reservation to be canceled.

---

## 🖥️ StayWise Dashboard

StayWise is an interactive web application developed using Streamlit.

The application provides several sections to help users explore hotel reservation data and interact with the trained machine learning model.

### 1. Dashboard Overview

Provides a general overview of hotel reservation performance.

Main components:

- Total reservations.
- Total canceled bookings.
- Total successful bookings.
- Overall cancellation rate.
- Booking status comparison by hotel.
- Cancellation rate comparison between City Hotel and Resort Hotel.
- Monthly reservation trends.

### 2. EDA & Business Insights

Presents the results of exploratory data analysis based on the three business questions.

Main components:

- Cancellation rate by deposit type.
- Booking changes and cancellation patterns.
- Guest behavior comparison.
- New versus repeated guest analysis.
- Room allocation mismatch analysis.
- Reservation cancellation patterns by room allocation.

### 3. Cancellation Prediction

Allows users to enter reservation characteristics and obtain a predicted cancellation outcome.

The prediction form includes:

- Hotel type.
- Lead time.
- Deposit type.
- Previous cancellations.
- Repeated guest status.
- Weekend stay duration.
- Weekday stay duration.
- Number of special requests.
- Reserved room type.

The application displays the predicted outcome and estimated cancellation probability based on the trained Random Forest model.

### 4. Model Insights

Provides information about the selected machine learning model.

Main components:

- Selected classification algorithm.
- Model evaluation metrics.
- Feature importance visualization.
- Model performance interpretation.

### 5. Prediction History

Displays previous predictions made during the current application session.

The prediction history helps users review the results of their prediction activities.

**Note:** Prediction history is session-based and is not permanently stored in a database.

---

## 🛠️ Technologies Used

### Programming Language

- Python

### Data Analysis and Manipulation

- Pandas
- NumPy

### Data Visualization

- Matplotlib
- Seaborn
- Plotly

### Machine Learning

- Scikit-learn
- Decision Tree Classifier
- Random Forest Classifier
- Joblib

### Web Application

- Streamlit

### Development Environment

- Jupyter Notebook
- Google Colab
- Visual Studio Code
- Git
- GitHub

---

## 📁 Project Structure

```text
Hotel-Reservation-Analysis/
│
├── app.py
│   └── Main Streamlit application
│
├── hotel_bookings.xlsx
│   └── Hotel booking dataset
│
├── hotel_cancellation_model.pkl
│   └── Trained Random Forest model
│
├── requirements.txt
│   └── Python dependencies
│
└── README.md
    └── Project documentation
```

---

## ⚙️ Installation and Setup

Follow these steps to run StayWise locally.

### 1. Clone the Repository

```bash
git clone https://github.com/claraaulsep/Hotel-Reservation-Analysis.git
```

### 2. Navigate to the Project Directory

```bash
cd Hotel-Reservation-Analysis
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

### 6. Open the Application

The application will be available at:

```text
http://localhost:8501
```

---

## 🚀 How to Use

1. Open the StayWise application.
2. Navigate through the sidebar menu.
3. Explore the reservation overview and business insights.
4. Open the Cancellation Prediction page.
5. Enter the reservation characteristics.
6. Submit the prediction form.
7. Review the predicted cancellation outcome and estimated probability.
8. Explore model performance and feature importance.
9. Review prediction history from the application session.

---

## 💡 Key Findings

Based on the analysis and modeling results, several important findings were identified:

- The overall hotel reservation cancellation rate is approximately 37.04%.
- City Hotel has a higher cancellation rate than Resort Hotel in the analyzed dataset.
- Non Refund reservations show a very high cancellation rate.
- Guests with previous cancellation records have a substantially higher cancellation rate.
- Repeated guests have a lower cancellation rate than new guests.
- Resort Hotel has a higher room allocation mismatch percentage than City Hotel.
- Deposit type and lead time are among the most important features used by the Random Forest model.
- The tuned Random Forest model achieved the highest F1-score of 64.96% among the evaluated models.

These findings can help hotel management better understand reservation behavior and identify booking patterns associated with cancellation risk.

---

## ⚠️ Limitations

Several limitations should be considered when interpreting the results:

1. **Historical Data:** The dataset contains historical reservations and does not necessarily represent current hotel booking behavior.

2. **Prediction Uncertainty:** Machine learning predictions are estimates based on historical patterns. They cannot guarantee whether a reservation will actually be canceled.

3. **Feature Limitations:** The model only uses selected reservation characteristics. Other factors, such as customer preferences, external events, and market conditions, are not fully represented.

4. **Group-Based Data Splitting:** Identical predictor feature groups were separated between training and testing datasets. However, some identical feature combinations have different target outcomes, meaning the available features cannot distinguish every reservation perfectly.

5. **Feature Importance Interpretation:** Feature importance represents the model's relative reliance on input variables and should not be interpreted as causal evidence.

6. **Prediction History:** The current application stores prediction history within the active session rather than a persistent database.

---

## 🔮 Future Improvements

Potential improvements for future development include:

- Adding more machine learning algorithms for comparison.
- Improving model performance through additional hyperparameter optimization.
- Applying probability calibration to improve the reliability of predicted probabilities.
- Implementing persistent prediction history using a database.
- Adding more detailed business analytics and interactive visualizations.
- Improving the user interface and dashboard experience.
- Incorporating additional reservation and customer information when available.
- Monitoring model performance using newer hotel reservation data.

---

## 👩‍💻 Author

**Clara Aulia Septiani**

Computer Science Student — Universitas Sriwijaya

Interested in Artificial Intelligence, Machine Learning, and Data Science.

GitHub: [@claraaulsep](https://github.com/claraaulsep)

---

## ⭐ Acknowledgements

This project was developed as an end-to-end data analysis and machine learning project, covering data preparation, exploratory analysis, model development, evaluation, and interactive application deployment.

Thank you for visiting **StayWise — Hotel Reservation Intelligence System**!
