# =============================================================================
# PROJECT 1: AI-Powered Fake News Detection Using Text Classification
# =============================================================================
# Name   : Prathamesh Pranay Chaumwal
# Roll No: 113460 
# Programme: Summer Internship in AI & ML 2026
# Institute: Indian Institute of Computing and Technology (IICT)
# Instructor: Dr. Ashok Gopalakrishnan
#
# DATASET:  WELFake Dataset
# SOURCE:   https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
# FILE:     WELFake_Dataset.csv
#
# HOW TO RUN:
#   1. Download WELFake_Dataset.csv from Kaggle (link above).
#   2. Place it in the SAME folder as this script / notebook.
#   3. Run all cells top to bottom.
#
# COLUMNS IN DATASET:
#   - serial_num : row index 
#   - title      : article headline
#   - text       : article body (main feature)
#   - label      : 0 = Fake, 1 = Real
# =============================================================================

# =============================================================================
# IMPORTS
# =============================================================================

# Pandas - Used to load and work with datasets (tables like Excel sheets)
import pandas as pd
# NumPy - Helps perform fast mathematical and numerical operations
import numpy as np
# re (Regular Expressions) - Used to clean text (remove symbols, numbers, etc.)
import re
# os - Helps access files and folders on the computer
import os
# warnings - Used to hide unnecessary warning messages
import warnings
warnings.filterwarnings('ignore') # Ignore all warning messages

# =============================================================================
# NLTK (Natural Language Toolkit)
# Used for text preprocessing in Machine Learning
# =============================================================================

import nltk

# These will download the required language resources (runs only once if already downloaded)
nltk.download('stopwords', quiet = True) # Common words like "the", "is", "and"
nltk.download('wordnet', quiet = True)  # Dictionary used for lemmatization
nltk.download('punkt', quiet = True) # Tokenizer used to split text into words

# Stopwords - Removes common words that usually don't add much meaning
from nltk.corpus import stopwords 

# Lemmatizer - Converts words to their base form (e.g., "running" → "run")
from nltk.stem import WordNetLemmatizer

# =============================================================================
# Scikit-Learn (Machine Learning Library)
# =============================================================================

# Converts text into numerical features that ML models can understand
from sklearn.feature_extraction.text import TfidfVectorizer
# Splits data into training/testing sets and performs cross-validation
from sklearn.model_selection import train_test_split, cross_val_score
# K-Nearest Neighbors (KNN) classification model
from sklearn.neighbors import KNeighborsClassifier
# Logistic Regression classification model
from sklearn.linear_model import LogisticRegression
# Random Forest classification model
from sklearn.ensemble import RandomForestClassifier
# Multi-Layer Perceptron (Basic Neural Network) classification model
from sklearn.neural_network import MLPClassifier

# Tools used to evaluate how well the ML model performs
from sklearn.metrics import (
    accuracy_score,             # Calculates prediction accuracy
    classification_report,      # Shows Precision, Recall & F1-Score
    confusion_matrix,           # Creates confusion matrix values
    ConfusionMatrixDisplay,     # Displays confusion matrix as a graph
    roc_auc_score,              # Calculates AUC score
    roc_curve                   # Generates ROC curve data
)

# =============================================================================
# Data Visualization
# =============================================================================

# Main plotting library
import matplotlib
# Makes graphs clearer by increasing image resolution
matplotlib.rcParams['figure.dpi'] = 120
# Used to create graphs and plots
import matplotlib.pyplot as plt
# Creates more attractive statistical graphs
import seaborn as sns

# =============================================================================
# Other Utility
# =============================================================================

# Counts how many times each item appears (useful for word frequencies)
from collections import Counter


# Confirmation message
print("All imports successful.")

# ============================================================================= 
# WEEK 1: DATA COLLECTION & CLEANING 
# =============================================================================

# Display a clear heading in the output for Week 1 
print("\n" + "="*60)
print("WEEK 1: DATA LOADING & TEXT CLEANING")
print("="*60)

# ── 1.1 Load Dataset ─────────────────────────────────────────────────────────

# Load the WELFake dataset into a Pandas DataFrame
df = pd.read_csv("WELFake_Dataset.csv")

# Remove unnecessary serial/index columns if they are present in the dataset
if 'Unnamed: 0' in df.columns or 'serial_num' in df.columns:
    df = df.drop(columns=[c for c in df.columns if 'Unnamed' in c or c == 'serial_num'])

# Display the number of articles and columns in the dataset
print(f"\nDataset loaded: {df.shape[0]:,} articles, {df.shape[1]} columns")

# Display all column names
print(f"Columns: {list(df.columns)}")

# Show the first 3 rows to quickly inspect the dataset
print(f"\nFirst 3 rows:\n{df.head(3)}")

# ── 1.2 Check for Missing Values ─────────────────────────────────────────────

# Check how many missing values are present in each column
print(f"\nMissing values per column:\n{df.isnull().sum()}")

# Replace missing titles with an empty string so text operations do not fail
df['title'] = df['title'].fillna('')

# Replace missing article text with an empty string
df['text'] = df['text'].fillna('')

# Combine the title and article body to create richer text information for the model
df['combined'] = df['title'] + ' ' + df['text']

# ── 1.3 Label Distribution ───────────────────────────────────────────────────

# Display the number of Fake and Real news articles in the dataset
print(f"\nLabel distribution:")
print(df['label'].value_counts().rename({0: 'Fake (0)', 1: 'Real (1)'}))

# Create a figure for visualizing the class distribution
plt.figure(figsize=(5, 4))

# Create a bar chart showing the number of Fake and Real news articles
df['label'].value_counts().rename({0: 'Fake', 1: 'Real'}).plot( 
    kind='bar', color=['#e74c3c','#2ecc71'], edgecolor='black'
)

# Add a title and axis labels to make the graph easier to understand
plt.title('Label Distribution: Real vs Fake News')
plt.xlabel('Category')
plt.ylabel('Count')

# Keep category labels horizontal for better readability
plt.xticks(rotation=0)

# Adjust spacing so all graph elements fit properly
plt.tight_layout()

# Save the label distribution graph as an image file
plt.savefig('plot_01_label_distribution.png')

# Display the graph 
plt.show()

# Confirm that the graph was saved successfully 
print("Saved: plot_01_label_distribution.png")

# ── 1.4 Text Cleaning Function ───────────────────────────────────────────────

# Load English stopwords such as "the", "is", and "and" for removal 
stop_words = set(stopwords.words('english'))

# Create a lemmatizer to convert words into their base form 
lemmatizer = WordNetLemmatizer()

# Define a function to clean and prepare article text for Machine Learning
def clean_text(text):
    """ 
    Full text cleaning pipeline: 
          - Convert text to lowercase 
          - Remove URLs 
          - Remove non-alphabetic characters 
          - Remove extra spaces 
          - Split text into individual words 
          - Remove stopwords and very short words 
          - Lemmatize words into their base form 
    """

    # Return an empty string if the input is not valid text 
    if not isinstance(text, str): 
        return ''

    # Convert all text to lowercase for consistency
    text = text.lower()

    # Remove website links and URLs from the text
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove numbers, punctuation, and symbols while keeping letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Remove extra spaces created during cleaning
    text = re.sub(r'\s+', ' ', text).strip()

    # Split the cleaned text into individual words
    tokens = text.split()

    # Remove stopwords and short words, then convert remaining words to base form
    tokens = [ 
        lemmatizer.lemmatize(t) 
        for t in tokens if t not in stop_words and len(t) > 2 
    ]

    # Join the cleaned words back into a single text string
    return ' '.join(tokens)

# Inform the user that text cleaning has started
print("\nCleaning text... (this may take 1-2 minutes on the full dataset)")

# Apply the cleaning function to every article in the dataset
df['clean_text'] = df['combined'].apply(clean_text)

# ── 1.5 Inspect Cleaned Text ─────────────────────────────────────────────────

# Select the first article as an example for comparison
idx = 0

# Display part of the original article before text cleaning
print(f"\nBefore cleaning:\n{df['combined'].iloc[idx][:200]}")

# Display the same article after text cleaning
print(f"\nAfter cleaning:\n{df['clean_text'].iloc[idx][:200]}")


# ── 1.6 Remove Empty Rows ────────────────────────────────────────────────────

# Remove rows where text cleaning produced an empty result
df = df[df['clean_text'].str.strip() != ''].reset_index(drop=True)

# Display the final number of usable articles after cleaning
print(f"\nRows after cleaning: {len(df):,}")