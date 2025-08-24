
# Heart Disease ML Pipeline

Place the dataset at `data/heart_disease.csv`. Ensure the target column is named one of: `target, disease, heart_disease, num, outcome, label`.

## Steps
1. Run `notebooks/01_data_preprocessing.ipynb`
2. Run `notebooks/02_pca_analysis.ipynb`
3. Run `notebooks/03_feature_selection.ipynb`
4. Run `notebooks/04_supervised_learning.ipynb`
5. Run `notebooks/05_unsupervised_learning.ipynb`
6. Run `notebooks/06_hyperparameter_tuning.ipynb`

The final model is saved to `models/final_model.pkl`. Preprocessor and PCA are saved to `models/` as well.

## Streamlit
```
streamlit run ui/app.py
```

## Requirements
See `requirements.txt`.
