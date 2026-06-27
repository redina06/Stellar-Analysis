# 🌌 Stellar Analytics

**Machine Learning Classification of Astronomical Objects using SDSS Photometric Data**

Stellar Analytics is an end-to-end data science project that classifies celestial objects (Quasars vs. Galaxies) from raw telescope brightness measurements, and presents the entire pipeline through a live, interactive web dashboard.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Dash](https://img.shields.io/badge/Plotly-Dash-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📖 Overview

Telescopes capture light from billions of objects in the sky. Hidden in that light are five brightness measurements (`u`, `g`, `r`, `i`, `z`) that are enough to tell whether an object is a **Galaxy** or a **Quasar** — without ever looking at an image.

This project automates that classification using machine learning, and wraps the whole workflow (data → features → model → results) in an interactive dashboard that anyone can explore, no coding required.

---

## 🎯 Objectives

- ✅ Automatically classify celestial objects (QSO / Galaxy) from photometric data
- ✅ Engineer scientifically meaningful **colour-index** features (u−g, g−r, r−i, i−z)
- ✅ Train and evaluate a **Random Forest** classifier
- ✅ Build a multi-page **interactive dashboard** with live filters and charts
- ✅ Keep results transparent and explainable — not a black box

---

## 🗂️ Dataset

`stellar_data.csv` — 1,000 real SDSS-style observations.

| Field | Description |
|---|---|
| ra, dec | Coordinates of the object in the sky |
| u, g, r, i, z | Brightness (magnitude) in five filters |
| class | Target label — QSO or GALAXY |

Four colour-index features are engineered from the raw magnitudes, since the difference between two brightness values reveals an object's true nature far better than a single value alone.

---

## 🔬 Methodology

Raw CSV Data → Cleaning → Feature Engineering (colour indices) → Train/Test Split (80/20) → Scaling → Random Forest Classifier (100 trees) → Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix) → Interactive Dash Dashboard

**Why Random Forest?** It handles non-linear patterns well, resists overfitting on a moderate dataset, and produces a feature-importance ranking — so the model can explain why it made a prediction.

---

## 📊 Dashboard

Built with **Plotly Dash**, the app has three pages:

| Page | What it does |
|---|---|
| Home | Project intro and navigation |
| Analytics Dashboard | Live filters (class, colour ranges, magnitude), KPI cards, colour-colour scatter plot, class distribution, magnitude histogram, confusion matrix, feature importance, downloadable filtered data |
| About | Project background, methodology summary, feedback form |

---

## 🛠️ Tech Stack

- **Python** — pandas, NumPy, scikit-learn
- **Plotly Dash** — interactive web dashboard
- **Jupyter Notebook** — exploratory analysis & model prototyping (stellar.ipynb)

---

## 🚀 Getting Started

git clone https://github.com/<your-username>/stellar-analytics.git
cd stellar-analytics
pip install -r requirements.txt
python dashboard.py

Then open http://127.0.0.1:8050 in your browser.

---

## 📁 Project Structure

stellar-analytics/
├── dashboard.py          # Interactive Dash web application
├── stellar.ipynb         # Data exploration & model training notebook
├── stellar_data.csv      # SDSS photometric dataset
└── README.md

---

## 📈 Results

The Random Forest model is evaluated on a held-out test set, with accuracy, precision, recall, F1-score, and a confusion matrix all visualised live in the dashboard — alongside a feature-importance chart confirming that the engineered colour indices are among the most predictive features.

---

## 🔭 Future Work

- Extend classification to include **Stars** as a third class
- Compare against Gradient Boosting / Neural Network models
- Connect live to the SDSS API for real-time classification
- Add user accounts and saved dashboard views

---

## 📄 License

This project is licensed under the MIT License.

---

*Built as a demonstration of a complete data science workflow — from raw scientific data to a deployable, explainable analytics tool.*