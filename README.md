# LankaTea Forecast AI

## Project Overview

LankaTea Forecast AI is a machine learning application designed to forecast monthly Colombo tea auction prices using historical price data.

The project uses time-series feature engineering and LightGBM to identify historical patterns and predict future tea prices.

## Objectives

- Analyse historical Sri Lankan tea auction prices.
- Develop baseline machine learning models.
- Train and optimize a LightGBM regression model.
- Evaluate and compare model performance.
- Develop an interactive Streamlit forecasting application.

## Dataset Source

World Bank Commodity Price Data (The Pink Sheet).

https://www.worldbank.org/en/research/commodity-markets

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Streamlit
- Matplotlib
- Seaborn

## Project Status

Under development.

## Academic Project

CM4371 – Machine Learning & Pattern Recognition



## Running the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/MNKolombage/LankaTea-Forecast-AI.git
cd LankaTea-Forecast-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Application Features

- Historical tea auction price dashboard
- Automatic next-month price forecasting
- Manual historical price input
- LightGBM model integration
- Baseline and advanced model comparison
- Interactive historical price visualization
- Feature importance analysis
- Downloadable forecast results

## Deployment

The application supports local deployment using Streamlit.