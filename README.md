# Heart Disease KNN — Streamlit

K-Nearest Neighbors (from scratch) heart disease prediction app.

## Live app

[Open Heart Disease KNN on Streamlit](https://knn-heart-disease-kwgebhcxtgtsnhgpyidqxi.streamlit.app/)

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. **New app** → select this repo
4. Main file: `app.py`
5. Deploy

## Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit UI |
| `knn_model.py` | KNN classifier (from notebook) |
| `heart.csv` | Heart disease dataset |
| `requirements.txt` | Python dependencies |
