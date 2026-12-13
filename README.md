# CS:GO Map Winner Prediction

A machine learning project that predicts the winner of a Counter-Strike: Global Offensive (CS:GO) map using historical match data, team rankings, map selection, and starting sides. The project combines exploratory data analysis, supervised learning, model optimization, and an interactive web application backed by a Flask REST API.

## Project Overview

The goal is to estimate which of two teams is more likely to win a map using information available before play, rather than relying on final scores or other post-match statistics. Three classification algorithms are compared against a majority-class baseline to evaluate their predictive performance.

## Key Features

- Data cleaning and exploratory data analysis (EDA).
- Ranking-based feature engineering and categorical one-hot encoding.
- Removal of post-match features to reduce target leakage.
- Baseline and tuned Logistic Regression, Random Forest, and Support Vector Machine (SVM) models.
- Hyperparameter optimization using five-fold cross-validation, GridSearchCV, and RandomizedSearchCV.
- Validation-based decision threshold optimization for SVM.
- Model evaluation using accuracy, precision, recall, F1-score, Macro F1-score, confusion matrices, and ROC-AUC.
- Flask prediction API with a saved Random Forest model.
- Interactive web interface with team selection, rankings, map selection, starting CT side, predicted winner, and estimated win probabilities.

## Dataset

The included dataset (`data/dataset.csv`) contains historical CS:GO map-level match records from January 2019 to March 2020.

| Property | Value |
| --- | ---: |
| Original records | 13,276 |
| Original columns | 19 |
| Records after cleaning | 13,074 |
| Final input features | 123 |
| Training samples | 10,459 |
| Test samples | 2,615 |

The target is `team1_win`: `1` indicates Team 1 wins, and `0` indicates Team 2 wins.

The feature set includes team identities (the 50 most frequent teams, with remaining teams grouped as `Other`), map name, team rankings, ranking difference, absolute ranking difference, ranking gap category, top-10 indicators, and the team starting on the Counter-Terrorist (CT) side.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Historical Match Data] --> B[Data Cleaning]
    B --> C[Feature Engineering and EDA]
    C --> D[Categorical Encoding]
    D --> E[Stratified 80/20 Train-Test Split]
    E --> F[Feature Scaling]
    F --> G[Baseline and Tuned Models]
    G --> H[Model Evaluation and Comparison]
    H --> I[Random Forest Model for Web Demo]
    I --> J[Flask REST API]
    J --> K[Interactive Web Interface]
```

Numerical ranking features are standardized using statistics fitted on the training set. The train-test split uses a fixed random seed of `42`.

## Model Performance

The following results are reported in the project's Jupyter notebook for the test set. Precision, recall, and F1 refer to the Team 1 win class; Macro F1 averages the two classes equally.

| Model | Accuracy | Precision | Recall | Macro F1 | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Baseline | 0.5396 | 0.5396 | 1.0000 | 0.3505 | 0.7009 | 0.5000 |
| Baseline Logistic Regression | 0.6141 | 0.6298 | 0.6910 | 0.6074 | 0.6590 | 0.6644 |
| Tuned Logistic Regression | **0.6325** | 0.6431 | 0.7165 | 0.6251 | **0.6778** | 0.6734 |
| Baseline Random Forest | 0.6061 | 0.6241 | 0.6790 | 0.5997 | 0.6504 | 0.6343 |
| Tuned Random Forest | 0.6260 | 0.6351 | **0.7215** | 0.6171 | 0.6755 | **0.6771** |
| Baseline SVM | 0.6161 | 0.6314 | 0.6931 | 0.6093 | 0.6608 | 0.6649 |
| Tuned SVM | 0.6298 | **0.6529** | 0.6704 | **0.6265** | 0.6615 | 0.6723 |

Bold values identify the best result among the trained machine learning models, excluding the dummy baseline.

### Key Findings

- **Tuned Logistic Regression** achieved the highest accuracy (63.25%) and positive-class F1-score (0.6778) among the trained models.
- **Tuned SVM** achieved the highest Macro F1-score (0.6265), providing the best balanced performance across both classes.
- **Tuned Random Forest** achieved the highest ROC-AUC (0.6771) and recall (72.15%) among the trained models. The web application uses this Random Forest configuration.

All tuned models outperform the majority-class baseline in accuracy, Macro F1, and ROC-AUC. The results indicate moderate predictive performance, with relatively small differences between the tuned models.

## Technologies

- **Machine Learning:** Python, scikit-learn, pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Jupyter Notebook
- **Backend:** Flask, Flask-CORS
- **Frontend:** HTML, CSS, JavaScript
- **Model Serialization:** pickle

## Project Structure

```text
ML-Term-Project/
├── data/
│   └── dataset.csv
├── ML-TermProject.ipynb
├── csgo_save_model.py
├── csgo_model.pkl
├── csgo_app.py
├── csgo_predictor.html
└── README.md
```

| File | Purpose |
| --- | --- |
| `ML-TermProject.ipynb` | Data analysis, preprocessing, training, tuning, and evaluation. |
| `csgo_save_model.py` | Trains and exports the tuned Random Forest model and preprocessing metadata. |
| `csgo_model.pkl` | Serialized model, scaler, feature names, and top-50 team list. |
| `csgo_app.py` | Flask REST API for model inference. |
| `csgo_predictor.html` | Interactive frontend for map winner predictions. |

## Getting Started

Run the following commands from the directory containing `csgo_app.py` and the `data` folder.

### 1. Install Dependencies

Python 3 is required. Install the project's dependencies:

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn flask flask-cors jupyter
```

### 2. Train or Regenerate the Model (Optional)

The project includes a saved model. To regenerate it, or if loading the pickle fails because of a scikit-learn version mismatch, run:

```bash
python csgo_save_model.py
```

This creates `csgo_model.pkl` in the current directory. Only load pickle files from trusted sources.

### 3. Start the Backend

```bash
python csgo_app.py
```

The API runs at `http://localhost:5000`.

### 4. Open the Web Application

Open `csgo_predictor.html` in your browser while the Flask server is running. Select the two teams, enter their rankings, choose a map and the starting CT team, and click **Predict Map Winner**.

> The frontend has a randomized ranking-based fallback when the API is unavailable. This is only a heuristic estimate, not a machine learning prediction. Keep the Flask server running to use the trained model.

### 5. Explore the Experiments (Optional)

```bash
jupyter notebook ML-TermProject.ipynb
```

Run the notebook cells in order to reproduce the analysis and model comparison.

## REST API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | API status |
| POST | `/predict` | Predict a map winner and estimated win probabilities |

Example request body for `POST /predict`:

```json
{
  "team1_name": "fnatic",
  "team2_name": "BIG",
  "team1_rank": 5,
  "team2_rank": 18,
  "map_name": "Mirage",
  "starting_ct_team": 1
}
```

The response includes `winner` (1 or 2), `team1_win_prob`, `team2_win_prob`, `confidence`, and `rank_diff`. The confidence label is based on the larger predicted probability; it is not a validated calibration measure.

## Limitations and Future Work

- The dataset is historical CS:GO data, not contemporary CS2 data.
- The random map-level split does not establish performance on future matches; chronological or match-grouped evaluation would provide a stronger test.
- Additional pre-match information, such as recent team form and map-specific win rates, may improve predictions.
- Probability calibration and more robust API input validation could improve the web demo.
- The Flask server is configured for local development, not production deployment.

## Contributors

- Samer Awayssa
- Momen Mhana

Academic machine learning term project supervised by Dr. Adnan Salman.
