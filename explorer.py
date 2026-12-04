"""
IMDB Dataset Explorer

An interactive tool to explore the IMDB movie review dataset.
It displays sentiment statistics, review length analysis,
graphs, keyword search results, and sample reviews.
"""

import pandas as pd
import matplotlib.pyplot as plt
import random
from pathlib import Path

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

# Locate the dataset relative to this Python file
DATASET_PATH = Path(__file__).resolve().parent.parent / "01_Dataset" / "IMDB Dataset.csv"

data = pd.read_csv(DATASET_PATH)

# Calculate review word counts
data["word_count"] = data["review"].apply(lambda review: len(str(review).split()))

print("=" * 60)
print("              IMDB DATASET EXPLORER")
print("=" * 60)
print(f"Dataset loaded successfully! Total reviews: {len(data):,}")


# --------------------------------------------------
# 2. SENTIMENT DISTRIBUTION
# --------------------------------------------------

def show_sentiment_distribution():
    """Display sentiment counts, percentages, and a pie chart."""

    counts = data["sentiment"].value_counts()
    percentages = data["sentiment"].value_counts(normalize=True) * 100

    print("\n--- SENTIMENT DISTRIBUTION ---")
    print(counts)
    print("\nSentiment percentages:")
    print(percentages.round(2))

    counts.plot(
        kind="pie",
        autopct="%1.1f%%",
        startangle=90,
        title="IMDB Review Sentiment Distribution"
    )

    plt.ylabel("")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 3. REVIEW LENGTH ANALYSIS
# --------------------------------------------------

def show_review_length_statistics():
    """Display statistical information about review lengths."""

    word_counts = data["word_count"]

    print("\n--- REVIEW LENGTH STATISTICS ---")
    print(f"Mean: {word_counts.mean():.2f} words")
    print(f"Median: {word_counts.median():.2f} words")
    print(f"Minimum: {word_counts.min()} words")
    print(f"Maximum: {word_counts.max()} words")
    print(f"Standard Deviation: {word_counts.std():.2f}")
    print(f"Variance: {word_counts.var():.2f}")

    print("\nMost common review length:")
    print(pd.cut(
        word_counts,
        bins=[0, 50, 100, 150, 200, 300, 500, float("inf")],
        labels=["1-50", "51-100", "101-150", "151-200",
                "201-300", "301-500", "500+"]
    ).value_counts().sort_index())

    # Histogram
    plt.figure(figsize=(9, 5))
    plt.hist(word_counts, bins=50)
    plt.title("Distribution of IMDB Review Lengths")
    plt.xlabel("Number of Words")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 4. SENTIMENT AND REVIEW LENGTH COMPARISON
# --------------------------------------------------

def compare_review_lengths():
    """Compare average review length between sentiment groups."""

    comparison = data.groupby("sentiment")["word_count"].mean()

    print("\n--- AVERAGE REVIEW LENGTH BY SENTIMENT ---")
    print(comparison.round(2))

    comparison.plot(
        kind="bar",
        title="Average Review Length by Sentiment",
        xlabel="Sentiment",
        ylabel="Average Word Count"
    )

    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 5. KEYWORD SEARCH
# --------------------------------------------------

def search_reviews():
    """Search the dataset for reviews containing a keyword."""

    keyword = input("\nEnter a word or phrase to search: ").strip()

    if not keyword:
        print("Search keyword cannot be empty.")
        return

    matches = data[
        data["review"].str.contains(keyword, case=False, na=False)
    ]

    print(f"\nFound {len(matches):,} reviews containing '{keyword}'.")

    if len(matches) == 0:
        return

    print("\nChoose how many reviews to display (maximum 5):")

    try:
        number = int(input("Number of reviews: "))
        number = max(1, min(number, 5))
    except ValueError:
        number = 3

    sample = matches.sample(n=min(number, len(matches)), random_state=None)

    for index, row in sample.iterrows():
        print("\n" + "-" * 60)
        print(f"Sentiment: {row['sentiment'].upper()}")
        print(f"Words: {row['word_count']}")
        print(row["review"])
        print("-" * 60)


# --------------------------------------------------
# 6. RANDOM REVIEW VIEWER
# --------------------------------------------------

def show_random_reviews():
    """Display random positive and negative reviews."""

    print("\n--- RANDOM POSITIVE REVIEW ---")

    positive_reviews = data[data["sentiment"] == "positive"]

    positive_review = positive_reviews.sample(1).iloc[0]

    print(f"\nWords: {positive_review['word_count']}")
    print(positive_review["review"])

    print("\n--- RANDOM NEGATIVE REVIEW ---")

    negative_reviews = data[data["sentiment"] == "negative"]

    negative_review = negative_reviews.sample(1).iloc[0]

    print(f"\nWords: {negative_review['word_count']}")
    print(negative_review["review"])


# --------------------------------------------------
# 7. DUPLICATE ANALYSIS
# --------------------------------------------------

def show_duplicate_count():
    """Display the number of duplicate rows in the dataset."""

    duplicate_count = data.duplicated().sum()

    print("\n--- DUPLICATE ANALYSIS ---")
    print(f"Duplicate rows: {duplicate_count:,}")


# --------------------------------------------------
# 8. MAIN MENU
# --------------------------------------------------

def main():
    """Run the interactive IMDB dataset explorer."""

    while True:

        print("\n" + "=" * 45)
        print("           IMDB EXPLORER MENU")
        print("=" * 45)

        print("1. Sentiment Distribution")
        print("2. Review Length Statistics")
        print("3. Compare Positive and Negative Reviews")
        print("4. Search Reviews by Keyword")
        print("5. View Random Positive and Negative Reviews")
        print("6. Duplicate Analysis")
        print("0. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":
            show_sentiment_distribution()

        elif choice == "2":
            show_review_length_statistics()

        elif choice == "3":
            compare_review_lengths()

        elif choice == "4":
            search_reviews()

        elif choice == "5":
            show_random_reviews()

        elif choice == "6":
            show_duplicate_count()

        elif choice == "0":
            print("\nThank you for using IMDB Dataset Explorer!")
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Please select a number from 0 to 6.")


# --------------------------------------------------
# 9. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()