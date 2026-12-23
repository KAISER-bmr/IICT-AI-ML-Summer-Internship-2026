# 📰 AI-Powered Fake News Detection Using Machine Learning

> **Summer Internship in Artificial Intelligence & Machine Learning – 2026**

---

## 📌 Project Overview

The **AI-Powered Fake News Detection** project focuses on developing a machine learning-based system that classifies news articles as **REAL** or **FAKE** using Natural Language Processing (NLP) and supervised machine learning algorithms.

The project uses the WELFake dataset and explores different text preprocessing techniques, feature extraction methods, and classification algorithms to identify patterns that distinguish genuine news from fake news.

Developed as part of the **Summer Internship in AI & ML 2026**, conducted by the **Indian Institute of Computing and Technology (IICT)**.

---

## 👨‍🎓 Project Information

| Details | Information |
|---|---|
| **Project Title** | AI-Powered Fake News Detection Using Text Classification and Machine Learning |
| **Author** | Prathamesh Pranay Chaumwal |
| **Roll Number** | 113460 |
| **Programme** | Summer Internship in AI & ML 2026 |
| **Institute** | Indian Institute of Computing and Technology (IICT) |
| **Supervisor** | Dr. Ashok Gopalakrishnan |
| **Domain** | Artificial Intelligence, Machine Learning & NLP |

---

## 🎯 Project Objectives

- Develop a machine learning system to classify news articles as Real or Fake.
- Apply NLP techniques to clean and preprocess textual data.
- Extract meaningful numerical features from news articles using TF-IDF.
- Implement and compare multiple machine learning classification algorithms.
- Evaluate model performance using standard classification metrics.
- Visualize model performance and identify important textual features.
- Demonstrate predictions on custom news headlines.

---

## 🛠 Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computations |
| Pandas | Dataset manipulation and analysis |
| NLTK | Text preprocessing and lemmatization |
| Scikit-learn | Feature extraction, model training and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |

---

## 📂 Dataset

This project uses the **WELFake Dataset**, a collection of real and fake news articles designed for fake news classification research.

**Dataset Source:** [WELFake Dataset – Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)

**Dataset File:** `WELFake_Dataset.csv`

The dataset is not included in this repository due to its file size.

### Dataset Features

| Column | Description |
|---|---|
| `serial_num` | Article serial number |
| `title` | News article headline |
| `text` | Main article content |
| `label` | Classification label (0 = Fake, 1 = Real) |

### Dataset Setup

1. Download the WELFake dataset from Kaggle.
2. Create a `data` folder inside the project directory.
3. Place `WELFake_Dataset.csv` inside the folder.

Expected location:

```text
Project1_FakeNewsDetection/data/WELFake_Dataset.csv
```

---

## ⚙️ Project Workflow & Methodology

The project is divided into four major development phases.

### Week 1: Data Collection & Cleaning

- Loaded and inspected the WELFake dataset.
- Removed unnecessary serial and index columns.
- Identified missing values and handled missing textual data.
- Combined article headlines and article bodies.
- Analyzed the distribution of Real and Fake news articles.
- Implemented a text cleaning function using NLP techniques.
- Removed URLs, special characters, stopwords, and unnecessary spaces.
- Applied lemmatization to convert words into their base forms.

### Week 2: Exploratory Data Analysis & Feature Extraction

- Analyzed article word counts and length distributions.
- Compared article lengths between Real and Fake news.
- Identified the most frequently occurring words in both categories.
- Applied **TF-IDF (Term Frequency–Inverse Document Frequency)** for numerical feature extraction.
- Generated unigram and bigram features.
- Split the dataset into training and testing sets using an 80:20 ratio.

### Week 3: Machine Learning Model Training

Implemented and trained four classification algorithms:

| Algorithm | Description |
|---|---|
| K-Nearest Neighbors (KNN) | Classifies articles based on similarity with neighboring data points. |
| Logistic Regression | Uses a linear classification approach to distinguish between Real and Fake news. |
| Random Forest | Combines multiple decision trees to make classification predictions. |
| Multi-Layer Perceptron (MLP) | Uses a neural network with multiple hidden layers to identify complex patterns. |

### Week 4: Model Evaluation & Visualization

- Compared model performance using Accuracy and ROC-AUC scores.
- Generated confusion matrices for all four models.
- Plotted ROC curves to evaluate classification performance.
- Identified the top 20 important textual features using Random Forest.
- Performed 5-fold cross-validation on Logistic Regression.
- Generated a final model comparison and ranking table.
- Implemented a live prediction function to classify custom news headlines.

---

## 📊 Generated Visualizations

The project generates seven visualizations to support data analysis and model evaluation.

| Visualization | Description |
|---|---|
| `plot_01_label_distribution.png` | Distribution of Real and Fake news articles. |
| `plot_02_word_count_distribution.png` | Comparison of article lengths between both categories. |
| `plot_03_top_words.png` | Most frequently occurring words in Real and Fake news. |
| `plot_04_model_comparison.png` | Accuracy and ROC-AUC comparison across all models. |
| `plot_05_confusion_matrices.png` | Confusion matrices for the four classification algorithms. |
| `plot_06_roc_curves.png` | ROC curve comparison for all trained models. |
| `plot_07_feature_importance.png` | Top 20 important words and bigrams identified by Random Forest. |

---

## 📂 Project Structure

```text
Project1_FakeNewsDetection/
│
├── data/
│   ├── .gitkeep
│   └── WELFake_Dataset.csv
│
├── fake_news_detection.py
├── requirements.txt
├── README.md
│
├── workflow_methodology.png
│
├── plot_01_label_distribution.png
├── plot_02_word_count_distribution.png
├── plot_03_top_words.png
├── plot_04_model_comparison.png
├── plot_05_confusion_matrices.png
├── plot_06_roc_curves.png
├── plot_07_feature_importance.png
│
├── Fake_News_Detection_Report.pdf
└── Fake_News_Detection_Presentation.pdf
```

*Note: The dataset and generated files should be included in the repository only if they are available and intended for sharing.*

---

## ▶️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/KAISER-bmr/IICT-AI-ML-Summer-Internship-2026
```

### 2. Navigate to the Project Directory

```bash
cd Project1_FakeNewsDetection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download `WELFake_Dataset.csv` from Kaggle and place it inside the `data/` directory.

### 5. Run the Project

```bash
python fake_news_detection.py
```

**Note:** Make sure the dataset path in the Python script matches its actual location. The current script uses a relative filename rather than `data/WELFake_Dataset.csv`.

---

## 📈 Model Evaluation

The performance of the four implemented classification algorithms is evaluated using:

- **Accuracy:** Measures the proportion of correctly classified articles.
- **Precision:** Measures how many predicted instances of a class are actually correct.
- **Recall:** Measures how many actual instances of a class are correctly identified.
- **F1-Score:** Balances Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.
- **Confusion Matrix:** Shows correct and incorrect classification predictions.
- **Cross-Validation:** Evaluates model performance across multiple data splits.

The final performance comparison is generated automatically when the script is executed.

---

## 🚧 Development Status

**Status: Implementation Completed – Final Validation Pending**

The primary project workflow has been implemented, covering data preprocessing, exploratory analysis, feature extraction, model training, evaluation, visualization, and custom news predictions.

Final performance validation and documentation updates are the remaining steps before project completion.

---

## 📄 License

This project has been developed for educational and academic purposes as part of the **Summer Internship in Artificial Intelligence & Machine Learning 2026** at IICT.
