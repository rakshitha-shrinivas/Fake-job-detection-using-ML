Fake Job Detection Using Machine Learning

A machine learning-based web application that identifies potentially fake job postings using Natural Language Processing (NLP) and classification algorithms.

About the Project

Fake job advertisements can mislead job seekers and create recruitment fraud risks. This project aims to help users identify suspicious job postings by analyzing job-related information and classifying it as Fake or Real.

The application uses text preprocessing, TF-IDF feature extraction and machine learning classification techniques.

Key Features

- Fake and real job classification.
- Text analysis using Natural Language Processing.
- TF-IDF feature extraction.
- Machine learning-based prediction.
- Web interface built using Flask.
- Job description and recruitment information analysis.

Technologies Used

- Python
- Flask
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF
- Naive Bayes
- Logistic Regression
- HTML and CSS
- Pandas and Scikit-learn

Project Structure

FakeGuard/
│
├── dataset/
│   └── jobs.csv
│
├── models/
│   ├── best.pkl
│   ├── lr.pkl
│   ├── nb.pkl
│   └── vec.pkl
│
├── modules/
│   ├── data.py
│   ├── ml.py
│   ├── nlp.py
│   └── url_check.py
│
├── templates/
│   └── index.html
│
└── app.py

Machine Learning Algorithms

1. Naive Bayes
2. Logistic Regression

How It Works

1. User provides job-related information.
2. Input text is processed using NLP techniques.
3. TF-IDF converts text into numerical features.
4. Trained machine learning models analyze the features.
5. The application generates a Fake or Real prediction.

Installation and Execution

1. Clone this repository:

git clone https://github.com/rakshitha-shrinivas/Fake-job-detection-using-ML.git

2. Navigate to the project folder:

cd Fake-job-detection-using-ML

3. Install the Python dependencies required by the application.

4. Run the application:

python app.py

5. Open the local URL displayed in your terminal.

Project Objective

To develop a machine learning-based solution that helps job seekers identify potentially fraudulent job advertisements and make more informed decisions.

Author

Rakshitha S.

MCA Student | Aspiring Software Developer

GitHub: https://github.com/rakshitha-shrinivas
