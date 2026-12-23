# 📧 AI-Powered Phishing Email Detection Using Machine Learning

> **Summer Internship in Artificial Intelligence & Machine Learning – 2026**

---

## 📌 Project Overview

The **AI-Powered Phishing Email Detection** project focuses on developing a machine learning-based system that classifies emails as **PHISHING** or **SAFE** using Natural Language Processing (NLP) and supervised machine learning algorithms.

The project uses email text data and explores different text preprocessing techniques, feature extraction methods, and classification algorithms to identify suspicious patterns commonly associated with phishing emails.

By combining TF-IDF text features with additional email metadata, the system aims to improve the identification of potentially malicious emails.

Developed as part of the **Summer Internship in AI & ML 2026**.

---

## 👨‍🎓 Project Information

| Details | Information |
|---|---|
| **Project Title** | AI-Powered Phishing Email Detection Using Text Classification and Machine Learning |
| **Author** | Prathamesh Pranay Chaumwal |
| **Programme** | Summer Internship in AI & ML 2026 |
| **Domain** | Artificial Intelligence, Machine Learning, NLP & Cybersecurity |

---

## 🎯 Project Objectives

- Develop a machine learning system to classify emails as Phishing or Safe.
- Apply NLP techniques to clean and preprocess email content.
- Extract meaningful numerical features from email text using TF-IDF.
- Extract additional metadata features that may indicate suspicious email behaviour.
- Combine text-based and metadata-based features for model training.
- Implement and compare multiple machine learning classification algorithms.
- Evaluate model performance using standard classification metrics.
- Visualize model performance and identify important features.
- Demonstrate predictions on custom email samples.

---

## 🛠 Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computations and array operations |
| Pandas | Dataset manipulation and analysis |
| NLTK | Text preprocessing, stopword removal and lemmatization |
| Scikit-learn | Feature extraction, model training and evaluation |
| SciPy | Combining sparse feature matrices |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |

---

## 📂 Dataset

This project uses the **Phishing Email Dataset**, containing email text samples categorized as phishing or safe emails.

**Dataset File:** `Phishing_Email.csv`

The dataset contains email content and corresponding classification labels.

### Dataset Features

| Column | Description |
|---|---|
| `Email Text` | Original email content |
| `Email Type` | Email classification (Phishing Email or Safe Email) |

For easier processing, the original columns are renamed:

| Original Column | Updated Column |
|---|---|
| `Email Text` | `text` |
| `Email Type` | `label_raw` |

### Target Label Encoding

| Email Category | Encoded Label |
|---|---:|
| Phishing Email | 1 |
| Safe Email | 0 |

### Dataset Setup

1. Obtain the `Phishing_Email.csv` dataset.
2. Create a `data` folder inside the project directory.
3. Place the dataset file inside the folder.

Expected location:

```text
Project2_PhishingEmailDetection/data/Phishing_Email.csv
```

*Note: Update the dataset source and setup instructions according to the actual source and file path used in the project.*

---

## ⚙️ Project Workflow & Methodology

The project is divided into four major development phases.

### Week 1: Data Collection & Cleaning

- Loaded and inspected the phishing email dataset.
- Removed unnecessary columns.
- Renamed dataset columns for easier processing.
- Identified and handled missing values.
- Encoded email categories into numerical labels.
- Analyzed the distribution of Phishing and Safe emails.
- Extracted metadata features from the original email content.
- Implemented a text cleaning function using NLP techniques.
- Replaced URLs with a common placeholder.
- Converted text to lowercase and removed unnecessary characters.
- Applied tokenization, stopword removal and lemmatization.
- Generated cleaned email text for further analysis.

### Week 2: Exploratory Data Analysis & Feature Extraction

- Analyzed email word counts and text length distributions.
- Compared email lengths between Phishing and Safe categories.
- Identified frequently occurring words in both categories.
- Applied **TF-IDF (Term Frequency–Inverse Document Frequency)** for numerical text feature extraction.
- Generated unigram and bigram features.
- Extracted six additional metadata features:

| Feature | Description |
|---|---|
| `URL Count` | Number of URLs present in the email. |
| `Urgent Words` | Count of words associated with urgency. |
| `Exclamations` | Number of exclamation marks in the email. |
| `Caps Ratio` | Ratio of uppercase characters in the email. |
| `Has URL` | Indicates whether the email contains a URL. |
| `Has Dollar Sign` | Indicates whether the email contains a dollar sign. |

- Scaled metadata features using MinMaxScaler.
- Combined TF-IDF and metadata features using sparse matrix operations.
- Split the dataset into training and testing sets using an 80:20 ratio.

### Week 3: Machine Learning Model Training

Implemented and trained four classification algorithms:

| Algorithm | Description |
|---|---|
| Logistic Regression | Uses a linear classification approach to distinguish between phishing and safe emails. |
| Random Forest | Combines multiple decision trees to make classification predictions. |
| Multinomial Naive Bayes | Uses probability-based classification and is commonly applied to text classification problems. |
| Multi-Layer Perceptron (MLP) | Uses a neural network to identify complex patterns in email data. |

Each model is trained and evaluated using the prepared feature representations.

### Week 4: Model Evaluation & Visualization

- Compared model performance using Accuracy and ROC-AUC scores.
- Generated confusion matrices for all four models.
- Plotted ROC curves to evaluate classification performance.
- Identified important metadata and text features using Random Forest feature importance.
- Performed 5-fold cross-validation on Logistic Regression.
- Generated a final model comparison and ranking table.
- Analyzed Precision and Recall to understand classification performance.
- Implemented a live prediction function to classify custom email samples.

---

## 📊 Generated Visualizations

The project generates visualizations to support exploratory data analysis and model evaluation.

| Visualization | Description |
|---|---|
| Label Distribution | Distribution of Phishing and Safe emails. |
| Word Count Distribution | Comparison of email lengths between both categories. |
| Top Words Comparison | Frequently occurring words in Phishing and Safe emails. |
| Model Comparison | Accuracy and ROC-AUC comparison across all four models. |
| Confusion Matrices | Classification performance of the four algorithms. |
| ROC Curves | ROC curve comparison for all trained models. |
| Feature Importance | Important features identified using Random Forest. |

*Note: Update the visualization names and filenames once the final plots have been saved.*

---

## 📂 Project Structure

```text
Project2_PhishingEmailDetection/
│
├── data/
│   ├── .gitkeep
│   └── Phishing_Email.csv
│
├── phishing_email_detection.py
├── requirements.txt
├── README.md
│
├── plot_01_label_distribution.png
├── plot_02_word_count_distribution.png
├── plot_03_top_words.png
├── plot_04_model_comparison.png
├── plot_05_confusion_matrices.png
├── plot_06_roc_curves.png
├── plot_07_feature_importance.png
│
├── Phishing_Email_Detection_Report.pdf
└── Phishing_Email_Detection_Presentation.pdf
```

*Note: The structure is a suggested layout. Include only files that actually exist in the repository.*

---

## ▶️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/KAISER-bmr/IICT-AI-ML-Summer-Internship-2026
```

### 2. Navigate to the Project Directory

```bash
cd Project2_PhishingEmailDetection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Obtain `Phishing_Email.csv` and place it inside the `data/` directory.

### 5. Download NLTK Resources

Run the following commands in Python:

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
```

### 6. Run the Project

```bash
python phishing_email_detection.py
```

**Note:** Make sure the dataset path in the Python script matches its actual location. If the dataset is stored inside the `data/` directory, use the corresponding relative path.

---

## 📈 Model Evaluation

The performance of the four implemented classification algorithms is evaluated using:

- **Accuracy:** Measures the proportion of correctly classified emails.
- **Precision:** Measures how many emails predicted as phishing are actually phishing.
- **Recall:** Measures how many actual phishing emails are correctly identified.
- **F1-Score:** Balances Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between phishing and safe emails.
- **Confusion Matrix:** Shows correct and incorrect classification predictions.
- **Cross-Validation:** Evaluates model performance across multiple data splits.

The final performance comparison is generated when the project is executed.

---

## 🚧 Development Status

**Status: Implementation Completed – Final Validation Pending**

The primary project workflow has been implemented, covering data preprocessing, exploratory analysis, metadata extraction, TF-IDF feature extraction, model training, evaluation, visualization, and custom email predictions.

Final performance validation, preprocessing improvements, and documentation updates are the remaining steps before project completion.

---

## 📄 License

This project has been developed for educational and academic purposes as part of the **Summer Internship in Artificial Intelligence & Machine Learning 2026**.