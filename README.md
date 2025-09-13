# Heart_Disease_Project

Comprehensive Machine Learning pipeline on the Heart Disease (UCI) dataset.

This archive contains notebooks, scripts, a sample trained model, and a Streamlit UI scaffold for prediction and visualization.

## Structure
See the file structure in the PDF/instruction. Main files included:
- data/heart_disease.csv (placeholder - see instructions to obtain dataset)
- notebooks/01_data_preprocessing.ipynb ... 06_hyperparameter_tuning.ipynb
- models/final_model.pkl (example serialized model created for demo)
- ui/app.py (Streamlit application)
- deployment/ngrok_setup.txt (instructions)
- results/evaluation_metrics.txt (example metrics)
- requirements.txt
- .gitignore

## How to use
1. Create a Python environment (e.g. `python -m venv venv` then `venv/bin/pip install -r requirements.txt`).
2. Download the Heart Disease dataset from UCI: https://archive.ics.uci.edu/ml/datasets/heart+Disease
   and save as `data/heart_disease.csv` or run the notebooks which include code to fetch a CSV (if available online).
3. Open notebooks in JupyterLab / Jupyter Notebook and run sequentially from `01_data_preprocessing.ipynb` to `06_hyperparameter_tuning.ipynb`.
4. To run the Streamlit UI (optional):
   ```bash
   streamlit run ui/app.py
   ```
   Use ngrok if you want to publish locally (see deployment/ngrok_setup.txt).

## Notes
- The notebooks contain fully-documented code for each step (preprocessing, PCA, feature selection, supervised & unsupervised learning, tuning).
- `models/final_model.pkl` is a demo model trained on synthetic data to illustrate pipeline saving/loading. Re-train using the actual dataset for production use.
