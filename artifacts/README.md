# Saved model artifacts

`model_registry.json` describes all available models, their preprocessing, validation-selected shared thresholds, fresh validation metrics, training configuration, and the Python package versions used to save them.

- `preprocessing/tfidf_vectorizer.joblib`: training-only 1,000-term unigram TF-IDF vectorizer.
- `preprocessing/pca_704.joblib`: training-only PCA used by U2-U5.
- `models/*.joblib`: scikit-learn classifiers for U2-U6.
- `models/*.pt`: PyTorch state dictionaries and the architecture/training settings for U7 and the four U8 MLP search runs.
- `models/*.npz`: float32 neural weights for CPU inference with NumPy. The CNNs use the final-report checkpoints.
- `models/letterboxd_u9_classifier.joblib`: the U9 one-vs-rest classifier on normalized MiniLM embeddings. The two built-in examples reuse their embeddings.
- `models/u10_cluster_centers.npy`: five k-means centers fitted on the validation embeddings. Cluster IDs are displayed from 1 to 5.
- `models/raw_tfidf_lr.joblib`: the logistic control on the original 1,000 TF-IDF features.

Use `letterboxd_project.predict`; its default threshold for each model comes from the validation partition. Never load joblib files from an untrusted source.
