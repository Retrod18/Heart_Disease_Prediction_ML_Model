# Heart Disease Model

A logistic regression over 13 clinic measurements that estimates the chance of heart disease and shows what moved the estimate.

> A learning project, not medical advice.

**Live site and dashboard: https://retrod18.github.io/Heart_Disease_Prediction_ML_Model/**

[![Heart Disease Model website](docs/hero.jpg)](https://retrod18.github.io/Heart_Disease_Prediction_ML_Model/)

## Run locally

```sh
git clone https://github.com/Retrod18/Heart_Disease_Prediction_ML_Model.git
cd Heart_Disease_Prediction_ML_Model
pip install -r requirements.txt
streamlit run heart_disease.py
```

## Fixed

In this dataset, `target = 1` means healthy and `target = 0` means heart disease. The app used to read it the other way round, so its answers were reversed. The saved model's weights show the direction: narrowed vessels, chest pain on exercise and ST depression all point to class 0. The app and website now report the chance of class 0, and the option labels follow the dataset's own coding.

## Files

| File | What it does |
| --- | --- |
| `ML_heart_disease_prediction.ipynb` | Analysis and training, comparing several classifiers |
| `heart_disease.py` | Streamlit app |
| `docs/` | The live website: the saved model running in the browser |
