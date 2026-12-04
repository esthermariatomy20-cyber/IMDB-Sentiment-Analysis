

"""
IMDB Movie Review Sentiment Analysis
===================================

This project analyzes IMDB movie reviews and classifies them
as positive or negative using Natural Language Processing
and Machine Learning.

Parts:
1. Load & Explore (Statistics)
2. Clean (NLP)
3. Classify (Machine Learning)

Dataset: IMDB Dataset.csv
Model: Multinomial Naive Bayes
Feature extraction: TF-IDF (Unigrams and Bigrams)
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from pathlib import Path
from bs4 import BeautifulSoup

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 65)
print("IMDB MOVIE REVIEW SENTIMENT ANALYSIS")
print("=" * 65)


# ============================================================
# 2. DATASET LOADING
# ============================================================

# Find the project folder automatically
project_folder = Path(__file__).resolve().parent.parent

# Dataset path
dataset_path = project_folder / "01_Dataset" / "IMDB Dataset.csv"

# Check whether the dataset exists
if not dataset_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {dataset_path}\n"
        "Please place IMDB Dataset.csv inside the 01_Dataset folder."
    )

# Load dataset
data = pd.read_csv(dataset_path)

print("\nPART 1 - LOAD & EXPLORE")
print("-" * 65)

print("Dataset loaded successfully!")
print("Number of rows:", data.shape[0])
print("Number of columns:", data.shape[1])

print("\nDataset columns:")
print(data.columns.tolist())

print("\nFirst five reviews:")
print(data.head())


# ============================================================
# TASK 1 - SENTIMENT DISTRIBUTION AND BASELINE
# ============================================================

print("\nTASK 1 - SENTIMENT DISTRIBUTION")
print("-" * 65)

sentiment_counts = data["sentiment"].value_counts()
sentiment_percentages = (
    data["sentiment"].value_counts(normalize=True) * 100
)

print("\nSentiment counts:")
print(sentiment_counts)

print("\nSentiment percentages:")
print(sentiment_percentages.round(2))

# Majority class baseline
majority_count = sentiment_counts.max()
baseline_accuracy = majority_count / len(data)

print("\nMajority Class Baseline:")
print(f"{baseline_accuracy:.4f} ({baseline_accuracy * 100:.2f}%)")


# ============================================================
# TASK 2 - REVIEW WORD COUNT STATISTICS
# ============================================================

print("\nTASK 2 - REVIEW WORD COUNT STATISTICS")
print("-" * 65)

# Calculate number of words in each review
data["word_count"] = data["review"].apply(
    lambda review: len(str(review).split())
)

mean_words = data["word_count"].mean()
median_words = data["word_count"].median()
variance_words = data["word_count"].var()
std_words = data["word_count"].std()

# Find the most common word-count interval
word_bins = pd.cut(
    data["word_count"],
    bins=np.arange(0, data["word_count"].max() + 100, 50),
    right=False
)

mode_band = word_bins.value_counts().idxmax()

print(f"Mean word count: {mean_words:.2f}")
print(f"Median word count: {median_words:.2f}")
print(f"Mode band: {mode_band}")
print(f"Variance: {variance_words:.2f}")
print(f"Standard deviation: {std_words:.2f}")


# ============================================================
# TASK 3 - MEAN VS MEDIAN AND DISTRIBUTION
# ============================================================

print("\nTASK 3 - MEAN VS MEDIAN")
print("-" * 65)

if mean_words > median_words:
    print("Distribution: Positively skewed (right-skewed)")
elif mean_words < median_words:
    print("Distribution: Negatively skewed (left-skewed)")
else:
    print("Distribution: Approximately symmetrical")

print("\nInterpretation:")
print(
    "The mean is higher than the median, suggesting that some "
    "long reviews increase the average. The median is a more "
    "representative measure of typical review length."
)


# ============================================================
# TASK 4 - REVIEW LENGTH BY SENTIMENT
# ============================================================

print("\nTASK 4 - WORD COUNT BY SENTIMENT")
print("-" * 65)

sentiment_word_count = data.groupby("sentiment")["word_count"].mean()

print("\nAverage word count by sentiment:")
print(sentiment_word_count.round(2))

print("\nInterpretation:")
print(
    "Positive and negative reviews have similar average word "
    "counts, indicating that review length alone does not "
    "strongly distinguish sentiment."
)


# ============================================================
# TASK 5 - DUPLICATE ROWS
# ============================================================

print("\nTASK 5 - DUPLICATE ANALYSIS")
print("-" * 65)

duplicate_count = data.duplicated().sum()

print("Duplicate rows:", duplicate_count)


# ============================================================
# PART 2 - TEXT CLEANING (NLP)
# ============================================================

print("\nPART 2 - CLEAN (NLP)")
print("-" * 65)

# Initialize NLP tools once
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

# Preserve negation words because they can change sentiment
negation_words = {
    "not", "no", "never", "nor", "neither", "cannot"
}

stop_words = stop_words - negation_words


# ============================================================
# TASK 7 - CLEANING FUNCTION
# ============================================================

def clean_review(text):
    """
    Clean a movie review by removing HTML, lowercasing,
    tokenizing, removing stopwords and punctuation,
    preserving negations, and lemmatizing words.

    Parameters:
        text (str): Original movie review.

    Returns:
        str: Cleaned review.
    """

    # Remove HTML tags
    text = BeautifulSoup(str(text), "html.parser").get_text()

    # Convert text to lowercase
    text = text.lower()

    # Tokenize text
    tokens = word_tokenize(text)

    # Remove non-alphabetic tokens and stopwords
    # Preserve important negation words
    cleaned_tokens = []

    for word in tokens:
        if word.isalpha() and word not in stop_words:
            cleaned_tokens.append(
                lemmatizer.lemmatize(word)
            )

    # Join tokens into cleaned text
    cleaned_text = " ".join(cleaned_tokens)

    return cleaned_text


# ============================================================
# TASK 8 - NLP TOOL INITIALIZATION
# ============================================================

print("NLP tools initialized successfully!")
print("Lemmatizer and stopwords loaded.")


# ============================================================
# TASK 9 - TIME CLEANING OF 1000 REVIEWS
# ============================================================

print("\nTASK 9 - CLEANING PERFORMANCE")
print("-" * 65)

sample_reviews = data["review"].head(1000)

start_time = time.time()

cleaned_1000 = sample_reviews.apply(clean_review)

end_time = time.time()

sample_cleaning_time = end_time - start_time

print("Reviews cleaned:", len(cleaned_1000))
print(f"Cleaning time: {sample_cleaning_time:.2f} seconds")
print(
    f"Processing speed: "
    f"{len(cleaned_1000) / sample_cleaning_time:.2f} reviews/sec"
)


# ============================================================
# TASK 10 - CLEANING STAGES AND STEMMING COMPARISON
# ============================================================

print("\nTASK 10 - TEXT CLEANING DEMONSTRATION")
print("-" * 65)

example_review = (
    "This movie was NOT good! The actors were playing "
    "terrible roles. <br /> I never enjoyed it."
)

print("\nOriginal review:")
print(example_review)

# Remove HTML
html_removed = BeautifulSoup(
    example_review, "html.parser"
).get_text()

print("\nHTML removed:")
print(html_removed)

# Lowercase
lowercase_text = html_removed.lower()

print("\nLowercase:")
print(lowercase_text)

# Tokenization
tokens = word_tokenize(lowercase_text)

print("\nTokenized:")
print(tokens)

# Stopword removal and lemmatization
cleaned_example = clean_review(example_review)

print("\nCleaned review:")
print(cleaned_example)

# Stemming vs lemmatization
stemmer = PorterStemmer()

comparison_words = [
    "studies", "playing", "actors", "enjoyed"
]

print("\nStemming vs Lemmatization:")
print("-" * 45)

for word in comparison_words:
    stemmed = stemmer.stem(word)
    lemmatized = lemmatizer.lemmatize(word)

    print(
        f"{word:12} | "
        f"Stem: {stemmed:10} | "
        f"Lemma: {lemmatized}"
    )

print("\nExplanation:")
print(
    "Stemming removes word endings using simple rules and may "
    "produce words that are not grammatically meaningful."
)

print(
    "Lemmatization converts words into meaningful base forms "
    "using linguistic knowledge."
)


# ============================================================
# CLEAN ALL 50,000 REVIEWS
# ============================================================

print("\nCleaning the full dataset...")
print("This may take several minutes.")

start_time = time.time()

data["cleaned_review"] = data["review"].apply(clean_review)

end_time = time.time()

full_cleaning_time = end_time - start_time

# Count empty cleaned reviews
empty_reviews = (
    data["cleaned_review"].str.strip() == ""
).sum()

print("\nFull Dataset Cleaning Results:")
print("Total reviews cleaned:", len(data))
print(f"Cleaning time: {full_cleaning_time:.2f} seconds")
print("Empty cleaned reviews:", empty_reviews)


# ============================================================
# PART 3 - CLASSIFY (MACHINE LEARNING)
# ============================================================

print("\nPART 3 - CLASSIFY (MACHINE LEARNING)")
print("-" * 65)


# ============================================================
# TASK 11 - SAMPLE AND TRAIN/TEST SPLIT
# ============================================================

print("\nTASK 11 - TRAIN/TEST SPLIT")
print("-" * 65)

# Use a sample of 20,000 reviews for faster model development
sample_data = data.sample(
    n=20000,
    random_state=42
)

X = sample_data["cleaned_review"]
y = sample_data["sentiment"]

print("\nSample size:", len(sample_data))
print("\nSample sentiment distribution:")
print(y.value_counts())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining sentiment distribution:")
print(y_train.value_counts())

print("\nTesting sentiment distribution:")
print(y_test.value_counts())


# ============================================================
# TASK 12 - TF-IDF AND NAIVE BAYES MODEL
# ============================================================

print("\nTASK 12 - TF-IDF AND MODEL TRAINING")
print("-" * 65)

# Configure TF-IDF
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.8,
    max_features=50000,
    sublinear_tf=True
)

# Learn vocabulary from training reviews only
# Transform test reviews using the learned vocabulary
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF transformation completed!")
print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)
print("Number of features:", len(tfidf.get_feature_names_out()))

# Initialize and train Naive Bayes
nb_model = MultinomialNB(alpha=0.5)

nb_model.fit(X_train_tfidf, y_train)

print("\nNaive Bayes model trained successfully!")


# ============================================================
# TASK 13 - MODEL EVALUATION
# ============================================================

print("\nTASK 13 - MODEL EVALUATION")
print("-" * 65)

# Generate predictions
y_pred = nb_model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy:.4f}")
print(f"Model Accuracy Percentage: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# Correct predictions
correct_predictions = (y_test == y_pred).sum()

print(
    f"\nCorrect Predictions: "
    f"{correct_predictions} / {len(y_test)}"
)

print(f"Baseline Accuracy: {baseline_accuracy:.4f}")
print(f"Model Accuracy: {accuracy:.4f}")


# ============================================================
# TASK 14 - TOP POSITIVE AND NEGATIVE FEATURES
# ============================================================

print("\nTASK 14 - SENTIMENT FEATURE ANALYSIS")
print("-" * 65)

feature_names = tfidf.get_feature_names_out()

# Find sentiment class indexes
positive_index = list(nb_model.classes_).index("positive")
negative_index = list(nb_model.classes_).index("negative")

# Extract log probabilities
log_prob_positive = nb_model.feature_log_prob_[positive_index]
log_prob_negative = nb_model.feature_log_prob_[negative_index]

# Calculate sentiment association score
sentiment_scores = (
    log_prob_positive - log_prob_negative
)

# Select top 20 positive features
positive_indices = np.argsort(
    sentiment_scores
)[-20:][::-1]

# Select top 20 negative features
negative_indices = np.argsort(
    sentiment_scores
)[:20]

print("\nTOP 20 POSITIVE WORDS / PHRASES")
print("-" * 40)

for index in positive_indices:
    print(feature_names[index])

print("\nTOP 20 NEGATIVE WORDS / PHRASES")
print("-" * 40)

for index in negative_indices:
    print(feature_names[index])


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PROJECT SUMMARY")
print("=" * 65)

print("Dataset size:", len(data))
print("Training size:", len(X_train))
print("Testing size:", len(X_test))
print("TF-IDF features:", len(feature_names))
print(f"Baseline accuracy: {baseline_accuracy * 100:.2f}%")
print(f"Model accuracy: {accuracy * 100:.2f}%")
print(f"Improvement over baseline: "
      f"{(accuracy - baseline_accuracy) * 100:.2f} percentage points")

print("\nSentiment classification completed successfully!")
print("=" * 65)
