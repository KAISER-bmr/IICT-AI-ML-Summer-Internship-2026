# =============================================================================
# PROJECT 2: AI-Driven Phishing Email Detection Using NLP
# =============================================================================
# Name   : Prathamesh Pranay Chaumwal
# Roll No: 113460
# Programme: Summer Internship in AI & ML 2026
# Institute: Indian Institute of Computing and Technology (IICT)
# Instructor: Dr. Ashok Gopalakrishnan
#
# DATASET:  Phishing Email Detection Dataset
# SOURCE:   https://www.kaggle.com/datasets/subhajournal/phishingemails
# FILE:     Phishing_Email.csv
#
# HOW TO RUN:
#   1. Download Phishing_Email.csv from Kaggle (link above).
#   2. Place it in the SAME folder as this script / notebook.
#   3. Run all cells top to bottom.
#
# COLUMNS IN DATASET:
#   - Email Text : raw email body (main feature)
#   - Email Type : "Phishing Email" or "Safe Email" (target)
#
# KEY DIFFERENCE FROM PROJECT 1:
#   This pipeline extracts BOTH text features (TF-IDF) AND structural
#   metadata features (URL count, urgency word count, exclamation marks,
#   caps ratio) — then combines them into a single feature matrix.
#   This reflects the real-world reality that phishing emails have both
#   suspicious LANGUAGE and suspicious STRUCTURE.
# =============================================================================

# =============================================================================
# IMPORTS
# =============================================================================

# Pandas - Used to load and work with datasets
import pandas as pd
# NumPy - Used for numerical and mathematical operations
import numpy as np
# re - Used for text cleaning with Regular Expressions
import re
# Warnings - Used to hide unnecessary warning messages
import warnings
warnings.filterwarnings('ignore')  # Ignore warning messages

# =============================================================================
# NLTK (Natural Language Toolkit)
# Used for text preprocessing
# =============================================================================

import nltk

# Downloads the required NLTK resources for text preprocessing
nltk.download('stopwords', quiet=True)  # Common words like "the", "is", "and"
nltk.download('wordnet',   quiet=True)  # Dictionary used for lemmatization
nltk.download('punkt',     quiet=True)  # Used to split text into words

# Stopwords - Removes common words that usually add little meaning
from nltk.corpus import stopwords
# Lemmatizer - Converts words into their base form
from nltk.stem  import WordNetLemmatizer

# =============================================================================
# Scikit-Learn (Machine Learning Library)
# =============================================================================

# Converts text into numerical TF-IDF features for ML models
from sklearn.feature_extraction.text import TfidfVectorizer
# Splits data and performs cross-validation
from sklearn.model_selection import train_test_split, cross_val_score
# Logistic Regression classification model
from sklearn.linear_model  import LogisticRegression
# Random Forest classification model
from sklearn.ensemble import RandomForestClassifier
# Multinomial Naive Bayes classification model
from sklearn.naive_bayes import MultinomialNB
# Multi-Layer Perceptron neural network classification model
from sklearn.neural_network import MLPClassifier
# Tools used for encoding labels and scaling numerical features
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, MaxAbsScaler
# Tools used to evaluate model performance
from sklearn.metrics                 (
    accuracy_score,                  # Calculates prediction accuracy
    classification_report,           # Shows Precision, Recall and F1-Score
    confusion_matrix,                # Creates confusion matrix values
    ConfusionMatrixDisplay,          # Displays confusion matrix as a graph
    roc_auc_score,                   # Calculates AUC score
    roc_curve                         # Generates ROC curve data
)
# Combines text features with additional metadata features
from scipy.sparse import hstack, csr_matrix

# =============================================================================
# DATA VISUALIZATION
# =============================================================================

# Main plotting library
import matplotlib
# Increases the resolution of generated graphs
matplotlib.rcParams['figure.dpi'] = 120
# Used to create graphs and plots
import matplotlib.pyplot as plt
# Used to create statistical and attractive visualizations
import seaborn as sns
# Counts how frequently items such as words appear
from collections import Counter


# Confirmation messages
print("All imports successful.")
print("Note: This pipeline uses TF-IDF + metadata features (combined matrix).")

# =============================================================================
# WEEK 1: DATA COLLECTION & CLEANING
# =============================================================================

# Displays the Week 1 heading in the output
print("\n" + "="*60)
print("WEEK 1: DATA LOADING & TEXT CLEANING")
print("="*60)

# ── 1.1 Load Dataset ─────────────────────────────────────────────────────────

# Loads the phishing email dataset into a Pandas DataFrame
df = pd.read_csv("Phishing_Email.csv")

# Removes any unnecessary unnamed index column if it exists
df = df.drop(columns=[c for c in df.columns if 'Unnamed' in str(c)], errors='ignore')

# Displays the dataset size, column names and first few rows
print(f"\nDataset loaded: {df.shape[0]:,} emails, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst 3 rows:\n{df.head(3)}")

# ── 1.2 Rename columns for consistency ───────────────────────────────────────

# Renames the original dataset columns to simpler names
# The dataset uses 'Email Text' and 'Email Type'
df = df.rename(columns={
    'Email Text': 'text',
    'Email Type': 'label_raw'
})

# ── 1.3 Check missing values ─────────────────────────────────────────────────

# Checks how many missing values are present in each column
print(f"\nMissing values:\n{df.isnull().sum()}")

# Replaces missing email text with an empty string
df['text'] = df['text'].fillna('')

# ── 1.4 Encode labels ────────────────────────────────────────────────────────

# Converts text labels into numerical labels for Machine Learning
# "Phishing Email" -> 1, "Safe Email" -> 0
df['label'] = (df['label_raw'] == 'Phishing Email').astype(int)

# Displays the number of phishing and safe emails
print(f"\nLabel distribution:")
print(df['label_raw'].value_counts())

# Shows the encoded label counts
print(f"\nEncoded: Phishing=1 ({df['label'].sum():,}) | "
      f"Safe=0 ({(df['label']==0).sum():,})")

# Plot label distribution

# Creates a bar graph showing phishing and safe email counts
plt.figure(figsize=(5, 4))
df['label_raw'].value_counts().plot(
    kind='bar', color=['#e74c3c', '#2ecc71'], edgecolor='black'
)

# Adds title and axis labels to the graph
plt.title('Label Distribution: Phishing vs Safe Emails')
plt.xlabel('Email Type')
plt.ylabel('Count')

# Adjusts the label angle for better readability
plt.xticks(rotation=15, ha='right')
plt.tight_layout()

# Saves the graph as an image file
plt.savefig('p2_plot_01_label_distribution.png')
plt.show()
print("Saved: p2_plot_01_label_distribution.png")

# ── 1.5 Metadata feature extraction ──────────────────────────────────────────

# Extracts structural features before cleaning the text
# This is the key addition over Project 1: structural features extracted
# BEFORE cleaning so URLs and punctuation are still present.

def extract_metadata(text):
    """
    Extract structural metadata from raw email text.
    These features capture suspicious STRUCTURE (not just language).
    """

    # Converts the input into a string to avoid datatype errors
    text = str(text)

    # Counts the number of URLs present in the email
    url_count = len(re.findall(r'https?://\S+|www\.\S+', text))

    # Counts words commonly associated with urgency or phishing attempts
    urgent_words = len(re.findall(
        r'\b(urgent|immediately|now|click|verify|suspend|expire|warning|'
        r'alert|limited|confirm|account|password|bank|prize|winner|free|'
        r'offer|act|login|update|security|billing|payment)\b',
        text.lower()
    ))

    # Counts exclamation marks in the email
    exclaim_count = text.count('!')

    # Calculates the proportion of uppercase characters
    caps_ratio = (sum(1 for c in text if c.isupper())
                  / max(len(text), 1))

    # Stores whether the email contains at least one URL
    has_url = int(url_count > 0)

    # Stores whether the email contains a dollar sign
    has_dollar = int('$' in text)

    # Returns all extracted metadata features
    return [url_count, urgent_words, exclaim_count,
            caps_ratio, has_url, has_dollar]


# Extracts metadata features from every email
print("\nExtracting metadata features...")
meta_raw = np.array([extract_metadata(t) for t in df['text']])

# Names given to each extracted metadata feature
meta_labels = ['URL Count', 'Urgent Words', 'Exclamations',
               'Caps Ratio', 'Has URL', 'Has Dollar Sign']

# Displays the size of the metadata feature matrix
print(f"Metadata matrix shape: {meta_raw.shape}")

# Converts metadata into a DataFrame for easier analysis
print(f"\nMean metadata values by class:")
meta_df = pd.DataFrame(meta_raw, columns=meta_labels)

# Adds the phishing/safe label to the metadata DataFrame
meta_df['label'] = df['label'].values

# Calculates the average metadata values for each class
print(meta_df.groupby('label').mean().rename(index={0:'Safe',1:'Phishing'}))

# Plot metadata comparison

# Calculates average metadata values for phishing emails
phishing_meta = meta_raw[df['label']==1].mean(axis=0)

# Calculates average metadata values for safe emails
safe_meta = meta_raw[df['label']==0].mean(axis=0)

# Creates positions for each metadata feature on the graph
x = np.arange(len(meta_labels))

# Creates a grouped bar chart for comparison
fig, ax = plt.subplots(figsize=(10, 5))

# Plots average metadata values for phishing emails
b1 = ax.bar(x - 0.2, phishing_meta, 0.4, label='Phishing',
            color='#e74c3c', edgecolor='black')

# Plots average metadata values for safe emails
b2 = ax.bar(x + 0.2, safe_meta, 0.4, label='Safe',
            color='#2ecc71', edgecolor='black')

# Adds feature names and graph labels
ax.set_xticks(x)
ax.set_xticklabels(meta_labels, rotation=15, ha='right')
ax.set_title('Metadata Feature Comparison: Phishing vs Safe Emails')
ax.set_ylabel('Mean Value')
ax.legend()

# Displays the numerical value above each bar
ax.bar_label(b1, fmt='%.2f', padding=2, fontsize=8)
ax.bar_label(b2, fmt='%.2f', padding=2, fontsize=8)

# Adjusts spacing and saves the graph
plt.tight_layout()
plt.savefig('p2_plot_02_metadata_comparison.png')
plt.show()
print("Saved: p2_plot_02_metadata_comparison.png")

# ── 1.5 Metadata feature extraction ──────────────────────────────────────────

# Extracts structural features before cleaning the text
# This is the key addition over Project 1: structural features extracted
# BEFORE cleaning so URLs and punctuation are still present.

def extract_metadata(text):
    """
    Extract structural metadata from raw email text.
    These features capture suspicious STRUCTURE (not just language).
    """

    # Converts the input into a string to avoid datatype errors
    text = str(text)

    # Counts the number of URLs present in the email
    url_count = len(re.findall(r'https?://\S+|www\.\S+', text))

    # Counts words commonly associated with urgency or phishing attempts
    urgent_words = len(re.findall(
        r'\b(urgent|immediately|now|click|verify|suspend|expire|warning|'
        r'alert|limited|confirm|account|password|bank|prize|winner|free|'
        r'offer|act|login|update|security|billing|payment)\b',
        text.lower()
    ))

    # Counts exclamation marks in the email
    exclaim_count = text.count('!')

    # Calculates the proportion of uppercase characters
    caps_ratio = (sum(1 for c in text if c.isupper())
                  / max(len(text), 1))

    # Stores whether the email contains at least one URL
    has_url = int(url_count > 0)

    # Stores whether the email contains a dollar sign
    has_dollar = int('$' in text)

    # Returns all extracted metadata features
    return [url_count, urgent_words, exclaim_count,
            caps_ratio, has_url, has_dollar]


# Extracts metadata features from every email
print("\nExtracting metadata features...")
meta_raw = np.array([extract_metadata(t) for t in df['text']])

# Names given to each extracted metadata feature
meta_labels = ['URL Count', 'Urgent Words', 'Exclamations',
               'Caps Ratio', 'Has URL', 'Has Dollar Sign']

# Displays the size of the metadata feature matrix
print(f"Metadata matrix shape: {meta_raw.shape}")

# Converts metadata into a DataFrame for easier analysis
print(f"\nMean metadata values by class:")
meta_df = pd.DataFrame(meta_raw, columns=meta_labels)

# Adds the phishing/safe label to the metadata DataFrame
meta_df['label'] = df['label'].values

# Calculates the average metadata values for each class
print(meta_df.groupby('label').mean().rename(index={0:'Safe',1:'Phishing'}))

# Plot metadata comparison

# Calculates average metadata values for phishing emails
phishing_meta = meta_raw[df['label']==1].mean(axis=0)

# Calculates average metadata values for safe emails
safe_meta = meta_raw[df['label']==0].mean(axis=0)

# Creates positions for each metadata feature on the graph
x = np.arange(len(meta_labels))

# Creates a grouped bar chart for comparison
fig, ax = plt.subplots(figsize=(10, 5))

# Plots average metadata values for phishing emails
b1 = ax.bar(x - 0.2, phishing_meta, 0.4, label='Phishing',
            color='#e74c3c', edgecolor='black')

# Plots average metadata values for safe emails
b2 = ax.bar(x + 0.2, safe_meta, 0.4, label='Safe',
            color='#2ecc71', edgecolor='black')

# Adds feature names and graph labels
ax.set_xticks(x)
ax.set_xticklabels(meta_labels, rotation=15, ha='right')
ax.set_title('Metadata Feature Comparison: Phishing vs Safe Emails')
ax.set_ylabel('Mean Value')
ax.legend()

# Displays the numerical value above each bar
ax.bar_label(b1, fmt='%.2f', padding=2, fontsize=8)
ax.bar_label(b2, fmt='%.2f', padding=2, fontsize=8)

# Adjusts spacing and saves the graph
plt.tight_layout()
plt.savefig('p2_plot_02_metadata_comparison.png')
plt.show()
print("Saved: p2_plot_02_metadata_comparison.png")

# ── 1.6 Text cleaning function ───────────────────────────────────────────────

# Loads English stopwords for removing common words
stop_words = set(stopwords.words('english'))

# Creates the lemmatizer used to convert words to their base form
lemmatizer = WordNetLemmatizer()

def clean_email(text):
    """
    Clean email text for NLP processing.
    URLs are replaced with 'urllink' token before removal
    so their presence is captured as a lexical feature.
    """

    # Returns an empty string if the input is not valid text
    if not isinstance(text, str):
        return ''

    # Replaces URLs with the word 'urllink' before cleaning
    text = re.sub(r'https?://\S+|www\.\S+', ' urllink ', text)

    # Converts all text to lowercase
    text = text.lower()

    # Removes numbers, punctuation and special characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Removes unnecessary extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Splits the cleaned text into individual words
    tokens = text.split()

    # Removes stopwords and short words, then lemmatizes each word
    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if t not in stop_words and len(t) > 2
    ]

    # Joins the processed words back into a single string
    return ' '.join(tokens)


# Applies the cleaning function to every email
print("\nCleaning email text...")
df['clean_text'] = df['text'].apply(clean_email)

# Removes rows where no useful text remains after cleaning
df = df[df['clean_text'].str.strip() != ''].reset_index(drop=True)

# Displays the number of emails remaining after cleaning
print(f"Rows after cleaning: {len(df):,}")

# Show before/after example

# Displays an example of the original email text
print(f"\nBefore cleaning:\n{df['text'].iloc[0][:200]}")

# Displays the same email after text preprocessing
print(f"\nAfter cleaning:\n{df['clean_text'].iloc[0][:200]}")

# =============================================================================
# WEEK 2: EXPLORATORY DATA ANALYSIS & FEATURE EXTRACTION
# =============================================================================

# Displays the Week 2 heading in the output
print("\n" + "="*60)
print("WEEK 2: EDA & FEATURE EXTRACTION")
print("="*60)

# ── 2.1 Email length analysis ─────────────────────────────────────────────────

# Calculates the number of words in each cleaned email
df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))

# Creates a figure to compare email word count distributions
plt.figure(figsize=(10, 4))

# Plots separate word count distributions for safe and phishing emails
for label, color, name in [(0,'#2ecc71','Safe'), (1,'#e74c3c','Phishing')]:
    subset = df[df['label'] == label]['word_count']
    plt.hist(subset, bins=50, alpha=0.6, color=color, label=name)

# Adds graph title, axis labels and legend
plt.title('Word Count Distribution: Phishing vs Safe Emails')
plt.xlabel('Word Count (after cleaning)')
plt.ylabel('Frequency')
plt.legend()

# Adjusts graph spacing and saves the visualization
plt.tight_layout()
plt.savefig('p2_plot_03_word_count.png')
plt.show()
print("Saved: p2_plot_03_word_count.png")

# Calculates and displays the average email length for both classes
print(f"\nMean word count — Phishing: {df[df['label']==1]['word_count'].mean():.0f} "
      f"| Safe: {df[df['label']==0]['word_count'].mean():.0f}")

# ── 2.2 Top words comparison ──────────────────────────────────────────────────

# Finds the most frequently occurring words in a collection of emails
def top_words(texts, n=15):
    return Counter(' '.join(texts).split()).most_common(n)

# Creates two side-by-side plots for comparing frequently used words
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Generates separate word frequency charts for phishing and safe emails
for ax, label, color, title in [
    (axes[0], 1, '#e74c3c', 'Top 15 Words in PHISHING Emails'),
    (axes[1], 0, '#2ecc71', 'Top 15 Words in SAFE Emails'),
]:

    # Extracts the 15 most common words and their frequencies
    words, counts = zip(*top_words(df[df['label']==label]['clean_text']))

    # Displays the word frequencies using a horizontal bar chart
    ax.barh(words[::-1], counts[::-1], color=color, edgecolor='black')

    # Adds the chart title and frequency label
    ax.set_title(title)
    ax.set_xlabel('Frequency')

# Adjusts spacing and saves the word comparison graph
plt.tight_layout()
plt.savefig('p2_plot_04_top_words.png')
plt.show()
print("Saved: p2_plot_04_top_words.png")

# ── 2.3 TF-IDF vectorisation ─────────────────────────────────────────────────

# Converts cleaned email text into numerical TF-IDF features
print("\nBuilding TF-IDF matrix...")
vectorizer = TfidfVectorizer(
    max_features=5000,      # Limits the vocabulary to 5000 features
    ngram_range=(1, 2),     # Considers individual words and two-word combinations
    min_df=2,               # Keeps terms appearing in at least 2 emails
    max_df=0.95,             # Removes terms appearing in more than 95% of emails
    sublinear_tf=True       # Applies logarithmic scaling to term frequencies
)

# Fits the vectorizer and transforms cleaned emails into a TF-IDF matrix
X_tfidf = vectorizer.fit_transform(df['clean_text'])
print(f"TF-IDF matrix shape: {X_tfidf.shape}")

# ── 2.4 Combine TF-IDF + metadata ────────────────────────────────────────────

# Scales metadata features to the [0,1] range so they are comparable
# with TF-IDF values
scaler_meta = MinMaxScaler()
meta_scaled = scaler_meta.fit_transform(meta_raw[:len(df)])

# Combines TF-IDF and metadata features horizontally into one matrix
X_combined = hstack([X_tfidf, csr_matrix(meta_scaled)])

# Separates the target labels from the input features
y = df['label']

# Displays the dimensions of the combined feature matrix
print(f"Combined feature matrix: {X_combined.shape}")
print(f"  ({X_tfidf.shape[1]} TF-IDF features + {meta_scaled.shape[1]} metadata features)")

# ── 2.5 Train/Test Split ─────────────────────────────────────────────────────

# Splits the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y,
    test_size=0.20,         # Reserves 20% of the data for testing
    random_state=42,        # Ensures the same split can be reproduced
    stratify=y              # Maintains the original class distribution
)
print(f"\nTrain: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# Prepare non-negative version for Naive Bayes
# (MultinomialNB requires non-negative features)

# Scales features using maximum absolute values without centering
scaler_nb = MaxAbsScaler()
X_nb = scaler_nb.fit_transform(X_combined)

# Creates separate training and testing sets for Naive Bayes
X_nb_train, X_nb_test, _, _ = train_test_split(
    X_nb, y, test_size=0.20, random_state=42, stratify=y
)

# Shifts feature values to ensure they are non-negative
# Uses the training minimum for both training and testing data
nb_min = X_nb_train.min()
X_nb_train_pos = X_nb_train - nb_min
X_nb_test_pos  = X_nb_test  - nb_min

print("Naive Bayes non-negative matrix prepared.")

# =============================================================================
# WEEK 3: MODEL TRAINING
# =============================================================================

# Displays the Week 3 heading in the output
print("\n" + "="*60)
print("WEEK 3: MODEL TRAINING")
print("="*60)

# ── 3.1 Define models ────────────────────────────────────────────────────────

# Defines four machine learning models for phishing email classification
# Note: Naive Bayes is new here (not in Project 1).
# It is a probabilistic model well-suited to text/NLP tasks.

models = {
    # Logistic Regression - A linear classification model
    'Logistic Regression': LogisticRegression(
        max_iter=1000, C=1.0, solver='lbfgs', random_state=42
    ),

    # Random Forest - Combines multiple decision trees for classification
    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=20,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    ),

    # Naive Bayes - A probabilistic model commonly used for text classification
    'Naive Bayes': MultinomialNB(
        alpha=0.1    # Smoothing parameter used to handle unseen features
    ),

    # Neural Network - Uses multiple layers to learn complex data patterns
    'Neural Network (MLP)': MLPClassifier(
        hidden_layer_sizes=(128, 64),  # Defines two hidden layers
        activation='relu',             # Uses ReLU as the activation function
        max_iter=300,                  # Sets the maximum training iterations
        early_stopping=True,           # Stops training when validation performance stops improving
        random_state=42                # Ensures reproducible results
    ),
}

# ── 3.2 Train and evaluate ────────────────────────────────────────────────────

# Stores the trained models and their evaluation results
results = {}

# Trains and evaluates each model one by one
for name, model in models.items():
    print(f"\nTraining: {name}...")

    # Naive Bayes uses the separately prepared non-negative feature matrix
    if name == 'Naive Bayes':

        # Trains the Naive Bayes model using the training dataset
        model.fit(X_nb_train_pos, y_train)

        # Predicts email categories for the testing dataset
        preds = model.predict(X_nb_test_pos)

        # Calculates the probability of an email being phishing
        proba = model.predict_proba(X_nb_test_pos)[:, 1]

    else:
        # Trains the remaining models using the combined feature matrix
        model.fit(X_train, y_train)

        # Predicts email categories for the testing dataset
        preds = model.predict(X_test)

        # Calculates the probability of an email being phishing
        proba = model.predict_proba(X_test)[:, 1]

    # Calculates the percentage of correct predictions
    acc = accuracy_score(y_test, preds)

    # Calculates the ROC-AUC score to evaluate classification performance
    auc = roc_auc_score(y_test, proba)

    # Stores predictions, probabilities and evaluation metrics for each model
    results[name] = {
        'model':  model,
        'preds':  preds,
        'proba':  proba,
        'acc':    acc,
        'auc':    auc,

        # Generates a detailed classification report for both email categories
        'report': classification_report(y_test, preds,
                                         target_names=['Safe', 'Phishing'])
    }

    # Displays the accuracy and ROC-AUC score of the current model
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")

# ── 3.3 Print classification reports ─────────────────────────────────────────

# Displays the classification report heading
print("\n" + "="*60)
print("CLASSIFICATION REPORTS")
print("="*60)

# Prints the detailed evaluation report for every trained model
for name, r in results.items():
    print(f"\n--- {name} ---")
    print(r['report'])

# =============================================================================
# WEEK 4: EVALUATION & VISUALISATION
# =============================================================================

# Displays the Week 4 heading in the output
print("\n" + "="*60)
print("WEEK 4: EVALUATION & VISUALISATION")
print("="*60)

# ── 4.1 Model comparison bar chart ────────────────────────────────────────────

# Extracts the names of all trained models
model_names = list(results.keys())

# Collects the accuracy and ROC-AUC scores of each model
accuracies = [results[n]['acc'] for n in model_names]
aucs       = [results[n]['auc'] for n in model_names]

# Creates positions and bar widths for the comparison chart
x     = np.arange(len(model_names))
width = 0.35

# Creates a figure to compare model performance
fig, ax = plt.subplots(figsize=(12, 5))

# Plots the accuracy scores of all models
bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy',
               color='#2e86de', edgecolor='black')

# Plots the ROC-AUC scores of all models
bars2 = ax.bar(x + width/2, aucs, width, label='ROC-AUC',
               color='#e84393', edgecolor='black')

# Adds graph labels, title and model names
ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Model Comparison: Phishing Email Detection')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')

# Sets the vertical axis range for better comparison
ax.set_ylim(0.5, 1.05)

# Displays the legend and numerical values above each bar
ax.legend()
ax.bar_label(bars1, fmt='%.3f', padding=3, fontsize=8)
ax.bar_label(bars2, fmt='%.3f', padding=3, fontsize=8)

# Adjusts spacing and saves the comparison chart
plt.tight_layout()
plt.savefig('p2_plot_05_model_comparison.png')
plt.show()
print("Saved: p2_plot_05_model_comparison.png")

# ── 4.2 Confusion matrices ────────────────────────────────────────────────────

# Creates a 2x2 layout to display confusion matrices for all four models
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Generates a confusion matrix for each trained model
for ax, (name, r) in zip(axes.flatten(), results.items()):

    # Compares actual labels with the model's predicted labels
    cm = confusion_matrix(y_test, r['preds'])

    # Displays the confusion matrix with Safe and Phishing categories
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Safe', 'Phishing']
    ).plot(ax=ax, colorbar=False, cmap='Reds')

    # Adds the model name and accuracy to the graph
    ax.set_title(f'{name}\nAcc={r["acc"]:.3f}', fontsize=10)

# Adds an overall title to the confusion matrix visualization
plt.suptitle('Confusion Matrices — Phishing Email Detection',
             fontsize=13, y=1.01)

# Adjusts spacing and saves the visualization
plt.tight_layout()
plt.savefig('p2_plot_06_confusion_matrices.png')
plt.show()
print("Saved: p2_plot_06_confusion_matrices.png")

# ── 4.3 ROC curves ────────────────────────────────────────────────────────────

# Creates a figure for comparing ROC curves of all models
plt.figure(figsize=(8, 6))

# Assigns a different color to each model's ROC curve
colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']

# Generates and plots ROC curves using actual labels and predicted probabilities
for (name, r), color in zip(results.items(), colors):

    # Calculates False Positive Rate and True Positive Rate
    fpr, tpr, _ = roc_curve(y_test, r['proba'])

    # Plots the ROC curve along with its AUC score
    plt.plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.3f})",
             color=color, linewidth=2)

# Adds a reference diagonal representing random classification
plt.plot([0,1],[0,1], 'k--', linewidth=1, label='Random Classifier')

# Adds axis labels, title and legend
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curves — Phishing Email Detection')
plt.legend(loc='lower right', fontsize=9)

# Adjusts spacing and saves the ROC curve visualization
plt.tight_layout()
plt.savefig('p2_plot_07_roc_curves.png')
plt.show()
print("Saved: p2_plot_07_roc_curves.png")

# ── 4.4 Feature importance (Random Forest) ───────────────────────────────────

# Retrieves the trained Random Forest model
rf_model = results['Random Forest']['model']

# Extracts the names of all TF-IDF features
tfidf_names = vectorizer.get_feature_names_out()

# Combines TF-IDF feature names with metadata feature names
all_names = np.concatenate([tfidf_names, meta_labels])

# Retrieves the importance score of each feature from Random Forest
importances = rf_model.feature_importances_

# Ensures feature names and importance scores have matching lengths
n_features = min(len(all_names), len(importances))

# Identifies the indices of the 20 most important features
top_idx = np.argsort(importances[:n_features])[-20:]

# Creates a horizontal bar chart for the top 20 features
plt.figure(figsize=(10, 7))
plt.barh(
    [all_names[i] for i in top_idx],
    importances[top_idx],
    color='#e74c3c', edgecolor='black'
)

# Adds axis label and chart title
plt.xlabel('Feature Importance (Mean Decrease in Impurity)')
plt.title('Top 20 Features — Random Forest (Phishing Detection)')

# Adjusts spacing and saves the feature importance chart
plt.tight_layout()
plt.savefig('p2_plot_08_feature_importance.png')
plt.show()
print("Saved: p2_plot_08_feature_importance.png")

# ── 4.5 Cross-validation ─────────────────────────────────────────────────────

# Performs 5-fold cross-validation on Logistic Regression
print("\nRunning 5-fold cross-validation on Logistic Regression...")
cv_scores = cross_val_score(
    LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    X_combined, y,
    cv=5,                    # Divides data into 5 folds
    scoring='accuracy',      # Uses accuracy to evaluate each fold
    n_jobs=-1                # Uses all available CPU cores
)

# Displays individual scores, average accuracy and score variation
print(f"CV Scores  : {cv_scores}")
print(f"CV Mean    : {cv_scores.mean():.4f}")
print(f"CV Std Dev : {cv_scores.std():.4f}")

# ── 4.6 Final summary ────────────────────────────────────────────────────────

# Displays the final results summary heading
print("\n" + "="*60)
print("FINAL RESULTS SUMMARY")
print("="*60)

# Creates a DataFrame containing the performance of all trained models
summary = pd.DataFrame({
    'Model':    list(results.keys()),
    'Accuracy': [f"{r['acc']:.4f}" for r in results.values()],
    'ROC-AUC':  [f"{r['auc']:.4f}" for r in results.values()],
})

# Assigns a rank to each model based on its accuracy
summary['Rank'] = pd.to_numeric(summary['Accuracy']).rank(
    ascending=False).astype(int)

# Sorts the models from highest to lowest accuracy
summary = summary.sort_values('Rank')

# Displays the final comparison table
print(summary.to_string(index=False))

# ── 4.7 Recall focus: phishing detection ─────────────────────────────────────

# Displays the recall analysis heading
print("\n" + "="*60)
print("RECALL ANALYSIS (Critical for Phishing Detection)")
print("="*60)

# Explains why identifying phishing emails is especially important
print("In phishing detection, FALSE NEGATIVES are most dangerous.")
print("A missed phishing email = a successful attack.\n")

# Imports additional metrics for evaluating phishing detection
from sklearn.metrics import recall_score, precision_score

# Calculates recall and precision for every trained model
for name, r in results.items():

    # Measures how many actual phishing emails were correctly identified
    recall = recall_score(y_test, r['preds'])

    # Measures how many predicted phishing emails were actually phishing
    precision = precision_score(y_test, r['preds'])

    # Displays recall and precision for the current model
    print(f"{name:25s}  Recall={recall:.4f}  Precision={precision:.4f}")

# ── 4.8 Live prediction demo ──────────────────────────────────────────────────

# Displays the live prediction demonstration heading
print("\n" + "="*60)
print("LIVE PREDICTION DEMO")
print("="*60)

# Creates a function to classify new email text using a trained model
def predict_email(text, model_name='Logistic Regression'):
    """Predict whether an email is phishing or safe."""

    # Extracts structural metadata features from the original email
    meta = extract_metadata(text)

    # Scales the extracted metadata using the previously fitted scaler
    meta_s = scaler_meta.transform([meta])

    # Cleans the email text before converting it into TF-IDF features
    clean = clean_email(text)
    tfidf = vectorizer.transform([clean])

    # Combines TF-IDF and metadata features into a single matrix
    X_vec = hstack([tfidf, csr_matrix(meta_s)])

    # Retrieves the selected trained model
    model = results[model_name]['model']

    # Applies the Naive Bayes adjustment when that model is selected
    if model_name == 'Naive Bayes':
        X_vec = X_vec - nb_min

    # Predicts the email category and its class probabilities
    pred  = model.predict(X_vec)[0]
    proba = model.predict_proba(X_vec)[0]

    # Converts the numerical prediction into a readable category
    label = 'PHISHING' if pred == 1 else 'SAFE'

    # Calculates the confidence percentage of the predicted category
    conf = f"{max(proba)*100:.1f}%"

    # Displays the input email and its prediction
    print(f"\nInput : {text[:80]}...")
    print(f"Result: {label}  (Confidence: {conf})")

    # Returns the predicted numerical label
    return pred


# Example predictions

# Tests the model using an email containing suspicious language and a URL
predict_email("URGENT: Your bank account has been compromised! "
              "Click here immediately to verify: http://fake-secure.xyz "
              "or your account will be suspended within 24 hours!!!")

# Tests the model using a normal workplace communication email
predict_email("Hi team, please find the agenda for Tuesday's project "
              "review meeting attached. Looking forward to seeing everyone.")

# Tests the model using an email containing a suspicious prize claim
predict_email("Congratulations! You have won $1,000,000. "
              "Send your bank details to claim@prize-winner.net NOW!")

# Tests the model using a normal newsletter notification
predict_email("Your monthly newsletter is ready. This month we cover "
              "advances in renewable energy and upcoming research events.")

# Displays the project completion message
print("\n" + "="*60)
print("PROJECT 2 COMPLETE")
print("All plots saved in current directory (prefix: p2_plot_)")
print("="*60)