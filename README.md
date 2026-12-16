# Fake Job Detection Using Machine Learning

## 📌 Project Overview

Fake Job Detection is a Machine Learning-based web application designed to identify fraudulent job postings and help job seekers avoid online recruitment scams.

The system uses Natural Language Processing (NLP), TF-IDF feature extraction and Machine Learning classification algorithms to analyze job-related information and predict whether a job posting is **Real or Fake**.

## 🎯 Project Objective

To develop an intelligent and user-friendly system that detects potentially fraudulent job opportunities using Machine Learning and NLP techniques.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Natural Language Processing:** NLP
- **Feature Extraction:** TF-IDF
- **Algorithms:** Multinomial Naive Bayes, Logistic Regression
- **Backend:** Flask
- **Data Processing:** Pandas, NumPy
- **Frontend:** HTML, CSS
- **Data Visualization:** Matplotlib, Seaborn

## ✨ Key Features

- Fake and real job classification.
- Job description analysis using NLP.
- Text cleaning and preprocessing.
- TF-IDF-based feature extraction.
- Multiple Machine Learning classification algorithms.
- Job URL verification (if supported by the submitted URL format).
- Recruitment information analysis (for supported input formats).
- Interactive web-based interface using Flask.
- Analytics dashboard and graphical visualization.
- Prediction results with clear alerts.

## 🏗️ System Architecture

FakeGuard follows a structured Machine Learning workflow.

### Workflow

1. **User Input:** The user submits job-related information.
2. **Data Extraction:** The system extracts text from supported input formats.
3. **Text Preprocessing:** Removes unwanted characters, HTML tags, URLs and stopwords.
4. **Feature Extraction:** TF-IDF converts processed text into numerical features.
5. **Model Processing:** Machine Learning algorithms analyze the extracted features.
6. **Prediction:** The system classifies the job posting as Real or Fake.
7. **Result Display:** The prediction and relevant analytics are displayed through the web interface.

### Architecture Flow

User Input  
↓  
Data Extraction  
↓  
NLP Text Preprocessing  
↓  
TF-IDF Feature Extraction  
↓  
Machine Learning Models  
↓  
Fake / Real Classification  
↓  
Result Display and Analytics

## 🤖 Algorithms Used

### 1. TF-IDF (Term Frequency–Inverse Document Frequency)

TF-IDF is a feature extraction technique that converts text documents into numerical representations. It assigns importance to words based on their frequency in a document and their rarity across the dataset.

### 2. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm commonly used for text classification. It estimates the probability that a job posting belongs to a particular class.

### 3. Logistic Regression

Logistic Regression is a supervised Machine Learning classification algorithm used to predict the probability of a job posting belonging to the Real or Fake category.

### Model Evaluation

The models can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC (where applicable)

## 📸 Project Preview

### Dashboard

[Dashboard Screenshot](https://github.com/user-attachments/assets/a35a6023-72bb-4954-a901-4854ab640e55)

### Job Verification

[Job Verification Screenshot](https://github.com/user-attachments/assets/0e537004-8c2a-4046-b6f0-51fed8aa1ab6)

### Analytics Dashboard

[Analytics Screenshot](https://github.com/user-attachments/assets/764fb8ea-1780-4054-bfb0-6d85d361c9a9)

### Model Training

[Model Training Screenshot](https://github.com/user-attachments/assets/a6e6e2f7-51e1-4285-870a-bf39346670c8)

## 📂 Project Structure

```text
Fake-job-detection-using-ML/
│
├── dataset/          # Dataset files
├── models/           # Trained ML models
├── modules/          # Data processing, NLP and ML modules
├── templates/        # HTML templates
├── uploads/          # Uploaded files
├── app.py            # Main Flask application
├── requirements.txt  # Project dependencies
├── .gitignore        # Git ignored files
└── README.md         # Project documentation
```

## ⚙️ Installation and Execution

### Prerequisites

- Python 3.x
- Git
- Code editor (VS Code recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/rakshitha-shrinivas/Fake-job-detection-using-ML.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Fake-job-detection-using-ML
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open the Application

Open the local Flask URL displayed in your terminal, usually:

```text
http://127.0.0.1:5000/
```

## 🚀 Future Enhancements

- Integrate advanced NLP models such as BERT.
- Improve prediction performance using larger and more diverse datasets.
- Add real-time job posting verification.
- Improve detection of suspicious recruitment websites.
- Develop a browser extension for job verification.
- Enhance the user interface and mobile responsiveness.
- Deploy the application to a cloud platform.

## 🔮 Project Applications

- Online job portals.
- Recruitment platforms.
- Job seekers and fresh graduates.
- Recruitment fraud awareness.
- Employment verification systems.

  ## 🌐 Live Demo

**Try FakeGuard here:**

https://fakeguard-yygw.onrender.com/

A Machine Learning-based web application for detecting potentially fraudulent job postings.

## 👩‍💻 Author

**Rakshitha S.**

MCA Student | Aspiring Software Developer

GitHub: https://github.com/rakshitha-shrinivas

---

⭐ If you find this project useful, consider giving the repository a star.
