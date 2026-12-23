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

# =============================================================================
# WEEK 2: EXPLORATORY DATA ANALYSIS & FEATURE EXTRACTION
# =============================================================================

# Display a clear heading in the output for Week 2
print("\n" + "="*60)
print("WEEK 2: EDA & FEATURE EXTRACTION (TF-IDF)")
print("="*60)


# ── 2.1 Article Length Analysis ──────────────────────────────────────────────

# Calculate the number of words in each cleaned article
df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))

# Create a figure for comparing article lengths
plt.figure(figsize=(10, 4))

# Plot separate word count distributions for Fake and Real news articles
for label, color, name in [(0,'#e74c3c','Fake'), (1,'#2ecc71','Real')]:
    subset = df[df['label'] == label]['word_count']
    plt.hist(subset, bins=50, alpha=0.6, color=color, label=name)

# Add a title and axis labels to the graph
plt.title('Word Count Distribution: Real vs Fake News')
plt.xlabel('Word Count (after cleaning)')
plt.ylabel('Frequency')

# Display a legend to distinguish Fake and Real news
plt.legend()

# Adjust spacing so all graph elements fit properly
plt.tight_layout()

# Save the article length distribution graph as an image file
plt.savefig('plot_02_word_count_distribution.png')

# Display the graph
plt.show()

# Confirm that the graph was saved successfully
print("Saved: plot_02_word_count_distribution.png")

# Calculate and display the average word count for each news category
print(f"\nMean word count — Fake: {df[df['label']==0]['word_count'].mean():.0f} "
      f"| Real: {df[df['label']==1]['word_count'].mean():.0f}")


# ── 2.2 Top Words Per Class ──────────────────────────────────────────────────

# Define a function to find the most frequently occurring words in a collection of texts
def top_words(texts, n=15):

    # Combine all articles and split them into individual words
    all_words = ' '.join(texts).split()

    # Count word occurrences and return the top n most frequent words
    return Counter(all_words).most_common(n)


# Create two side-by-side graphs for comparing word frequencies
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Generate separate word frequency charts for Fake and Real news
for ax, label, color, title in [
    (axes[0], 0, '#e74c3c', 'Top 15 Words in FAKE News'),
    (axes[1], 1, '#2ecc71', 'Top 15 Words in REAL News'),
]:

    # Get the 15 most frequent words and their occurrence counts
    words, counts = zip(*top_words(df[df['label']==label]['clean_text']))

    # Create a horizontal bar chart to display word frequencies
    ax.barh(words[::-1], counts[::-1], color=color, edgecolor='black')

    # Add a title and frequency label to the chart
    ax.set_title(title)
    ax.set_xlabel('Frequency')

# Adjust spacing so both graphs fit properly
plt.tight_layout()

# Save the top words comparison graph as an image file
plt.savefig('plot_03_top_words.png')

# Display the graphs
plt.show()

# Confirm that the graph was saved successfully
print("Saved: plot_03_top_words.png")


# ── 2.3 TF-IDF Vectorisation ─────────────────────────────────────────────────

# Inform the user that TF-IDF feature extraction has started
print("\nBuilding TF-IDF matrix...")

# Initialize TF-IDF Vectorizer to convert cleaned text into numerical features
vectorizer = TfidfVectorizer(
    max_features=10000,     # Select the top 10,000 terms as features
    ngram_range=(1, 2),     # Consider individual words and two-word combinations
    min_df=3,               # Ignore terms appearing in fewer than 3 documents
    max_df=0.90,            # Ignore terms appearing in more than 90% of documents
    sublinear_tf=True       # Apply logarithmic scaling to term frequencies
)

# Fit the vectorizer on the cleaned articles and transform them into a TF-IDF matrix
X = vectorizer.fit_transform(df['clean_text'])

# Store the original labels separately as the target variable
y = df['label']

# Display the dimensions of the generated TF-IDF matrix
print(f"TF-IDF matrix shape: {X.shape}")
print(f"  {X.shape[0]:,} articles × {X.shape[1]:,} features")


# ── 2.4 Train/Test Split ─────────────────────────────────────────────────────

# Split the dataset into training and testing sets for model development and evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,         # Reserve 20% of the data for testing
    random_state=42,        # Ensure the same split is generated every time
    stratify=y              # Preserve the Fake and Real news proportions in both sets
)

# Display the number of samples assigned to the training and testing sets
print(f"\nTrain set: {X_train.shape[0]:,} | Test set: {X_test.shape[0]:,}")

# Display the number of Fake and Real articles in the training set
print(f"Train label balance — Fake: {(y_train==0).sum()} | Real: {(y_train==1).sum()}")

# Display the number of Fake and Real articles in the testing set
print(f"Test  label balance — Fake: {(y_test==0).sum()}  | Real: {(y_test==1).sum()}")

# =============================================================================
# WEEK 3: MODEL TRAINING
# =============================================================================

# Display a clear heading in the output for Week 3
print("\n" + "="*60)
print("WEEK 3: MODEL TRAINING")
print("="*60)


# ── 3.1 Define All Four Models ───────────────────────────────────────────────

# Create a dictionary containing four Machine Learning classification models
models = {

    # K-Nearest Neighbors - Classifies articles based on the similarity of nearby data points
    'KNN (k=5)': KNeighborsClassifier(
        n_neighbors=5,          # Consider the 5 nearest neighbors for classification
        metric='cosine',        # Use cosine similarity to compare text features
        algorithm='brute'       # Check all training samples to calculate distances
    ),

    # Logistic Regression - Predicts whether an article belongs to Fake or Real news
    'Logistic Regression': LogisticRegression(
        max_iter=1000,          # Allow up to 1000 iterations for model convergence
        C=1.0,                  # Set the regularisation strength
        solver='lbfgs',         # Use the L-BFGS optimization algorithm
        random_state=42         # Ensure reproducible results
    ),

    # Random Forest - Combines multiple decision trees to make predictions
    'Random Forest': RandomForestClassifier(
        n_estimators=200,       # Create 200 decision trees
        max_depth=20,           # Limit the maximum depth of each tree
        min_samples_leaf=2,     # Require at least 2 samples in each leaf
        random_state=42,        # Ensure reproducible results
        n_jobs=-1               # Use all available CPU cores for training
    ),

    # Multi-Layer Perceptron - Uses a neural network to identify patterns in text features
    'Neural Network (MLP)': MLPClassifier(
        hidden_layer_sizes=(128, 64),  # Create two hidden layers with 128 and 64 neurons
        activation='relu',             # Use ReLU as the activation function
        max_iter=300,                  # Allow up to 300 training iterations
        early_stopping=True,           # Stop training when validation performance stops improving
        random_state=42                # Ensure reproducible results
    ),
}


# ── 3.2 Train Models and Collect Predictions ─────────────────────────────────

# Create an empty dictionary to store model predictions and evaluation results
results = {}

# Train each model and evaluate its predictions using the testing dataset
for name, model in models.items():

    # Display the name of the model currently being trained
    print(f"\nTraining: {name}...")

    # Train the model using the training features and their corresponding labels
    model.fit(X_train, y_train)

    # Predict whether each testing article is Fake or Real
    preds = model.predict(X_test)

    # Obtain prediction probabilities if supported, otherwise use decision scores
    proba = (model.predict_proba(X_test)[:, 1]
               if hasattr(model, 'predict_proba')
               else model.decision_function(X_test))

    # Calculate the percentage of correctly classified articles
    acc = accuracy_score(y_test, preds)

    # Calculate ROC-AUC to measure how well the model distinguishes between both classes
    auc = roc_auc_score(y_test, proba)

    # Store the trained model, predictions, scores, and classification report
    results[name] = {
        'model':  model,
        'preds':  preds,
        'proba':  proba,
        'acc':    acc,
        'auc':    auc,
        'report': classification_report(y_test, preds,
                                         target_names=['Fake', 'Real'])
    }

    # Display the accuracy and ROC-AUC scores for the current model
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")


# ── 3.3 Print Full Classification Reports ────────────────────────────────────

# Display a heading before printing the detailed model evaluation results
print("\n" + "="*60)
print("CLASSIFICATION REPORTS")
print("="*60)

# Display the classification report for each trained model
for name, r in results.items():

    # Print the name of the model being evaluated
    print(f"\n--- {name} ---")

    # Display Precision, Recall, F1-Score, and Support for each class
    print(r['report'])

