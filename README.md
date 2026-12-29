# Food Analysis backend

The API server for [Food Analysis](https://github.com/moonwsb/foodanalysis), a Flutter app that checks photos of food labels for gluten and sugar. The server reads the Turkish and English text on a photo with EasyOCR, applies keyword rules and two trained classifiers, and returns the findings in Turkish.

## How it relates to the main repository

[foodanalysis](https://github.com/moonwsb/foodanalysis) contains the Flutter app and the notebook with the analysis code, and explains how the analysis works. This repository runs the same rules as a standalone server and includes the trained models:

| File | Content |
| --- | --- |
| `app.py` | FastAPI server: OCR, rules, and predictions |
| `colyak_model.pkl` | Gluten classifier, trained on ingredient lists labelled by keyword rules |
| `diyabet_model.pkl` | Sugar classifier, trained on USDA food data labelled by sugar content |
| `Procfile` | Start command for hosts such as Railway |

Both classifiers use TF-IDF features and logistic regression and were trained on English data. The keyword rules cover Turkish and English.

The Llama explanations, added to the notebook in December 2026, are not part of this server. Without them, the app shows only the rule-based explanation.

## Run the server

Use Python 3.13. The models were saved with scikit-learn 1.6.1, which has no ready-made package for Python 3.14.

```sh
pip install -r requirements.txt
uvicorn app:app --port 8000
```

The first analysis takes longer because EasyOCR downloads its own models (about 90 MB).

On the same computer, the Flutter app finds the server without extra settings.

## Send a label photo

```sh
curl http://127.0.0.1:8000/predict \
  -F "file=@label.jpg" \
  -F "analysis_type=celiac"
```

`analysis_type` is `celiac` (gluten), `diabetes` (sugar), or `both`. For a label that lists wheat flour, the answer is:

```json
{
  "sonuc": "RISKLI",
  "aciklama": "Su gluten kaynaklari tespit edildi: bugday",
  "bulunanlar": ["bugday"]
}
```

The fields are the result, the explanation, and the detected terms. With `both`, `sonuc` is `BOTH` and the fields of each analysis start with `celiac_` or `diabetes_`.

> [!NOTE]
> OCR can miss or misread words. Check the original label before making dietary decisions.
