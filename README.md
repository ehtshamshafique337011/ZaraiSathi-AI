# 🌾 ZaraiSathi AI
### An Intelligent Machine Learning-Based Crop Recommendation and Agricultural Advisory System

<p align="center">
  <b>Smart Farming Through Artificial Intelligence and Machine Learning</b>
</p>

---

## 📌 About the Project

**ZaraiSathi AI** is an intelligent machine learning-based agricultural advisory system designed to help farmers and agricultural learners make better crop selection decisions.

The system analyses soil nutrients and environmental conditions using a trained machine learning classification model and recommends a suitable crop based on the provided agricultural data.

The application provides an interactive and user-friendly web dashboard developed with Python and Streamlit.

The project aims to support smarter agricultural decisions, improve resource utilization, and demonstrate the practical application of machine learning in agriculture.

## 🎯 Project Objectives

- Develop an intelligent crop recommendation system using machine learning.
- Analyse soil nutrients and environmental conditions.
- Recommend suitable crops based on seven input features.
- Display crop prediction probabilities when supported by the model.
- Provide a crop gallery based on trained model classes.
- Maintain prediction history using an SQLite database.
- Compare machine learning algorithms using evaluation metrics.
- Develop an interactive and user-friendly agricultural dashboard.

## 🚀 Key Features

### 1. Home Dashboard
- Interactive home page.
- Total saved predictions.
- Number of supported crop classes.
- Prediction statistics.
- Model connection status.

### 2. Crop Recommendation
Users provide seven agricultural input values:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

The machine learning model analyses these values and recommends a suitable crop.

### 3. Crop Gallery
- Displays crops supported by the trained model.
- Crop photographs where available.
- Crop emoji fallback where images are unavailable.

### 4. Prediction History
- Save previous crop recommendations.
- View prediction records.
- Search historical predictions.
- Download prediction history as CSV.
- Delete selected records.

### 5. Model Comparison
- Compare machine learning algorithms.
- Display evaluation metrics.
- Interactive performance charts.
- Model comparison results.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application framework |
| Pandas | Data processing |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| Joblib | Model persistence |
| Plotly | Interactive visualization |
| SQLite | Database management |
| Jupyter Notebook | Model development and training |

## 🤖 Machine Learning Algorithms

The project compares the following classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score

## 📂 Project Structure

```text
ZaraiSathi-AI/
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── trained_model.pkl
│
├── graphs/
│   └── model_comparison_results.csv
│
├── assets/
│   └── crops/
│
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Actual filenames and folders should match your project.*

## ⚙️ Installation and Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/ZaraiSathi-AI.git
```

### Step 2: Navigate to Project Folder

```bash
cd ZaraiSathi-AI
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run Application

```bash
python -m streamlit run dashboard/app.py
```

### Step 5: Open Application

Visit the following address in your browser:

```text
http://localhost:8501
```

## 📊 Dataset and Input Features

The system uses a crop recommendation dataset containing soil and environmental measurements.

| Feature | Description |
|---|---|
| N | Nitrogen content |
| P | Phosphorus content |
| K | Potassium content |
| Temperature | Environmental temperature (°C) |
| Humidity | Relative humidity (%) |
| pH | Soil acidity or alkalinity |
| Rainfall | Rainfall measurement (mm) |

The target variable is the crop label.

## 🌍 Project Scope

ZaraiSathi AI is developed as an educational prototype and a foundation for locally validated agricultural decision support, with a focus on Panjeera, Kotli, Azad Jammu and Kashmir.

The recommendations should be verified using local agricultural knowledge and actual field conditions.

## ⚠️ Limitations

- Recommendations are limited to crop classes available in the training dataset.
- Prediction probabilities are model estimates, not guarantees of crop success.
- Public datasets may not fully represent local soil and climate conditions.
- Prediction quality depends on accurate input measurements.
- Prediction history currently uses a local SQLite database.

## 🔮 Future Enhancements

- AI-based crop leaf disease detection.
- Crop yield prediction.
- Live weather API integration.
- Urdu language support.
- Farmer registration and authentication.
- Cloud-based database integration.
- Local agricultural dataset collection and validation.
- Agricultural expert recommendations.

## 👨‍💻 Developer Information

**Developer:** Muhammad Ehtsham

**Registration Number:** 2023-uok-03922

**University:** University of Kotli, Azad Jammu and Kashmir

**Faculty:** Computing & Engineering

**Department:** CS & IT

**Program:** BS Information Technology

**Semester:** 6th Semester

**Session:** 2023–2027

**Project Supervisor:** Dr. Yasir Shabbir

## 📚 References

- [Python Documentation](https://docs.python.org/3/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Plotly Documentation](https://plotly.com/python/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)

---

<p align="center">
  🌾 <b>ZaraiSathi AI</b>
  <br>
  <i>Smart Farming Through Machine Learning</i>
</p>

