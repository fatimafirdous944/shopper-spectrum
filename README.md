# Shopper Spectrum - Streamlit app

Two modules: product recommendations (item-based collaborative filtering) and customer segmentation (K-Means on RFM).

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` - the app
- `artifacts/` - saved models created by the notebook (`Shopper_Spectrum.ipynb`)
- `requirements.txt` - scikit-learn is pinned to the version that created the saved model

If you re-run the notebook and replace the files in `artifacts/`, make sure the scikit-learn version
in `requirements.txt` matches the one used in the notebook (`import sklearn; sklearn.__version__`).
