# Movie Genre Predictor

[Try the live app](https://movie-genreprediction-ai.onrender.com/) · [Read the final report](web/final-report.pdf)

A short synopsis can suggest several genres. Movie Genre Predictor scores **Action, Comedy, Drama, Horror and Romance** independently. Paste a description or choose a validation example, select a model and see which scores cross its decision threshold. Use the same text with another model to compare decisions. **Proje sonuçları** shows the final scores and the U10 clustering result.

## Data and evaluation

The project uses version 2 of the [Letterboxd Movies dataset](https://www.kaggle.com/datasets/gsimonx37/letterboxd). Movie IDs join descriptions to genre annotations. After removing missing and duplicate descriptions and requiring at least one target genre, 353,277 eligible films remain. The fixed sample contains 10,000 films. Their split is stored in [the ID manifest](data/splits/letterboxd_split_u5.csv). There are 7,020 training, 1,490 validation and 1,490 test films, with seed 470. Labels overlap, from 1,071 Action films to 5,730 Drama films.

The classical models use unigram TF-IDF fitted on training data (1,000 features). U2–U5 additionally use 704 PCA components. U7 and U8 compare MLPs. U9 freezes a multilingual MiniLM encoder, normalizes its 384-dimensional mean-pooled embedding and fits five logistic classifiers. The final controls compare logistic regression with and without PCA and two 1D CNNs. Each model has its own validation-selected shared threshold.

## Final macro-F1 results

| Method | Validation | Test |
|---|---:|---:|
| U2 · kNN | 0.5060 | 0.4720 |
| U3 · Logistic regression + PCA | 0.5394 | 0.5381 |
| U4 · Decision tree | 0.4236 | 0.3997 |
| U5 · Random forest | 0.4279 | 0.4213 |
| U5 · Gradient boosting | 0.4763 | 0.4744 |
| U6 · Linear SVM | 0.5221 | 0.5092 |
| U7 · MLP | 0.5003 | 0.4996 |
| U8 · Selected MLP | 0.5115 | 0.4970 |
| U9 · Frozen MiniLM + logistic regression | 0.6089 | 0.5931 |
| Final · TF-IDF + logistic regression | 0.5395 | 0.5400 |
| Final · TF-IDF + 1D CNN | 0.4799 | 0.4547 |
| Final · Token sequence + 1D CNN | 0.5006 | 0.4755 |

Macro-F1 gives each genre equal weight. Always predicting Drama yields 0.1464 on validation. Test scores here use the saved or reproduced models evaluated in the final report. The [earlier progress comparison](REPORT.md) records the historical weekly runs. The strongest result is MiniLM on this single split. Its validation Horror false positives fell from 140 with the PCA logistic baseline to 74, but it missed 115 of 199 Romance films.

U10 also ran k-means on the validation embeddings. Five clusters had the best silhouette (0.0271 for k from 2 to 8). Agreement with the binary Horror label was near zero (ARI −0.0018, NMI 0.0104). These clusters are an unsupervised analysis and do not supply genre probabilities.

## Run locally

From the checkout with Python 3.10+:

```bash
python -m pip install -e .
python -m letterboxd_project.webapp --port 8765
```

Visit [localhost:8765](http://127.0.0.1:8765). The two example descriptions have cached U9 embeddings. The app still computes their five scores using the trained classifier. New descriptions use the same float32 encoder and 128-token limit. On first use the encoder downloads its pinned tokenizer and 471 MB weights from Hugging Face. To prepare them before a live demonstration, run:

```bash
python -m letterboxd_project.minilm
```

The model files are streamed to disk, with SHA-256 verification of downloads. The encoder maps the weights from disk and reads the word vectors needed for each input. Set `MOVIE_MODEL_CACHE` to choose the download directory. A matching local Hugging Face snapshot also works. The [encoder model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) describes its pretrained weights.

## Command line and Python

```bash
python -m letterboxd_project.predict examples/sample_descriptions.csv --model u9_minilm_lr --artifacts artifacts --output predictions.csv
```

```python
from letterboxd_project.predict import predict

rows, scores = predict(["Two friends set off on a road trip."], "raw_tfidf_lr", "artifacts")
print(rows)
```

The input CSV needs a `description` column and can include `id`. Results contain five scores and five binary decisions. The [registry](artifacts/model_registry.json) lists the available model IDs, thresholds and validation results. The `u8_selected_mlp` alias selects the best U8 run. The SVM uses sigmoid-transformed decision scores without probability calibration.

## Reproduce the course experiments

Download the version of `movies.csv` and `genres.csv` matching the manifest into `data/raw/`. Train the U2–U8 models into a separate directory:

```bash
python -m pip install -e ".[training]"
python -m letterboxd_project.train_all --data-dir data/raw --split-manifest data/splits/letterboxd_split_u5.csv --output artifacts-retrained --with-u8-search
```

The checked-in final model bundle includes the U9 classifier, both CNNs, their vocabulary where applicable, and the PCA-free logistic baseline. The final report describes these additional experiments, model selection and limitations. Raw dataset files are obtained separately. The project recorded the dataset licence as GPL-3. The repository has no separate licence for project code or trained heads.
