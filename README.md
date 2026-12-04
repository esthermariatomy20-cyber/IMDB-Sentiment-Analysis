# 🎬 IMDb Movie Review Sentiment Analysis

A Machine Learning and Natural Language Processing (NLP) project that analyzes IMDb movie reviews and classifies them as **Positive** or **Negative** using TF-IDF and Multinomial Naive Bayes.

## 📌 Project Overview

This project explores a dataset of 50,000 IMDb movie reviews and builds a sentiment classification model to understand the opinions expressed in movie reviews.

The project covers data exploration, statistical analysis, text preprocessing, feature extraction, model training, and performance evaluation.

## 🎯 Objectives

- Explore and analyze IMDb movie review data.
- Understand positive and negative sentiment distribution.
- Calculate review word-count statistics.
- Clean and preprocess text using NLP techniques.
- Convert text into numerical features using TF-IDF.
- Train a Multinomial Naive Bayes classifier.
- Evaluate model performance using classification metrics.

## 📂 Dataset

- **Dataset:** IMDb Dataset of 50K Movie Reviews
- **Total Reviews:** 50,000
- **Positive Reviews:** 25,000
- **Negative Reviews:** 25,000
- **Features:** Review and Sentiment

The dataset is available on Kaggle. Search for *IMDb Dataset of 50K Movie Reviews*.

Place the downloaded CSV file inside `01_Dataset/` with the filename `IMDB Dataset.csv`.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- NLTK
- BeautifulSoup
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes

## ⚙️ Project Workflow

### 1. Data Exploration
- Dataset loading and inspection
- Sentiment distribution analysis
- Mean, median, variance and standard deviation
- Review length comparison
- Duplicate detection

### 2. Text Preprocessing
- HTML tag removal
- Lowercase conversion
- Tokenization
- Stopword removal while preserving negations
- Lemmatization

### 3. Machine Learning
- 20,000 reviews selected for model development
- 80% training and 20% testing
- TF-IDF feature extraction
- Multinomial Naive Bayes classification

### 4. Model Evaluation
- Accuracy score
- Precision
- Recall
- F1-score
- Confusion matrix
- Top positive and negative words and phrases

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Dataset size | 50,000 |
| Training samples | 16,000 |
| Testing samples | 4,000 |
| TF-IDF features | 50,000 |
| Baseline accuracy | 50% |
| Model accuracy | **88.17%** |

### Confusion Matrix

```text
[[1730  268]
 [ 205 1797]]
```

The model achieved approximately **88.17% accuracy**, outperforming the 50% majority-class baseline.

## 📁 Project Structure

```text
IMDb-Sentiment-Analysis/
│
├── 01_Dataset/
│   └── IMDB Dataset.csv
│
├── 02_Analysis/
│   ├── IMDB_Sentiment_Analysis.ipynb
│   └── imdb_analysis.py
│
├── 03_Output/
│   └── sample_run.txt
│
├── 04_Documentation/
│   └── insights.txt
│
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Install the required libraries

```bash
python -m pip install pandas numpy matplotlib beautifulsoup4 nltk scikit-learn
```

### 3. Download the NLTK resources

Run this once in Python:

```python
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 4. Add the dataset

Place `IMDB Dataset.csv` inside the `01_Dataset` folder.

### 5. Run the Python script

```bash
python 02_Analysis/imdb_analysis.py
```

## ⚠️ Limitations

- A 20,000-review sample was used for model development.
- Duplicate reviews were identified but not removed.
- Basic lemmatization was used.
- The model may not understand sarcasm, irony, or complex context.
- The classifier supports only positive and negative sentiment.

## 🔮 Future Improvements

- Use advanced lemmatization techniques.
- Remove duplicate reviews before training.
- Experiment with Logistic Regression and other classifiers.
- Explore deep learning models such as LSTM and BERT.
- Improve handling of sarcasm and contextual expressions.

## 👩‍💻 Author

**Esthermaria Tomy**

First-Year Computer Science Engineering Student  
Specialization: Artificial Intelligence

Interested in Artificial Intelligence, Machine Learning, Cybersecurity and innovative technology.

---

⭐ If you find this project interesting, feel free to explore the repository!
