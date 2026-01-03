# Amazon Quality Intelligence Engine (Customer Insight Pipeline)

Overview
--------
The Amazon Quality Intelligence Engine is a modular, production-ready pipeline that:
- Ingests Amazon product reviews (CSV)
- Cleans and normalizes data
- Runs RoBERTa-based sentiment analysis (cardiffnlp/twitter-roberta-base-sentiment)
- Flags anomalies (sarcasm / potential fake reviews)
- Generates sentence embeddings (SentenceTransformer)
- Clusters reviews with KMeans and auto-labels clusters using KeyBERT
- Exports enriched CSV reports and a management summary JSON
- Provides a FastAPI endpoint for single-review inference (sentiment + cluster theme)

Repository layout
-----------------
- config/config.yaml — central configuration
- data/ — expected place for `amazon.csv` input (placeholder)
- src/ — modular Python package
- scripts/
  - run_pipeline.py — full-pipeline CLI
  - evaluate_model.py — evaluation CLI
- app/main.py — FastAPI app (POST /analyze)
- outputs/ — pipeline outputs produced at runtime
- cache/ — optional cache for embeddings
- requirements.txt — pinned libs
- Dockerfile — containerize API/pipeline

Architecture (high level)
-------------------------
1) Data Ingestion & Preprocessing
   - load CSV -> clean text -> normalize ratings and categories

2) Sentiment + Anomaly Detection
   - RoBERTa pipeline (cardiffnlp)
   - Rule-based anomaly detection (sarcasm / fake review)

3) Embeddings & Clustering
   - SentenceTransformer -> embeddings
   - KMeans -> clusters
   - PCA -> 2D coords for visualization

4) Automated Labeling & Reporting
   - KeyBERT extracts cluster-level themes
   - Export enriched CSV + management_summary.json
   - Save KMeans model + cluster themes for inference

5) API (FastAPI)
   - Loads persisted KMeans + models on startup
   - POST /analyze returns sentiment + assigned cluster theme

Simple ASCII diagram
-------------------
Raw CSV -> Preprocessing -> Sentiment (RoBERTa) -> Embeddings -> KMeans -> KeyBERT -> Reports
                                                \
                                                 -> Persist KMeans + Themes -> API

Quickstart (local)
------------------
1. Install dependencies:
   pip install -r requirements.txt

2. Place your `amazon.csv` into `data/amazon.csv` or adjust `config/config.yaml`

3. Run pipeline:
   python scripts/run_pipeline.py --config config/config.yaml

4. Evaluate:
   python scripts/evaluate_model.py --config config/config.yaml

5. Run API:
   uvicorn app.main:app --host 0.0.0.0 --port 8000

API Usage
---------
POST /analyze
Request JSON:
{
  "review": "This product's battery life is incredible!"
}

Response JSON:
{
  "sentiment_label": "Positive",
  "sentiment_score": 0.98,
  "cluster_id": 2,
  "cluster_theme": "battery / life"
}

Notes & Next Steps
------------------
- Add unit tests and CI (recommended).
- Consider model caching and GPU support when deploying at scale.
- Add sample `amazon.csv` with schema documentation.
- Add authentication to the FastAPI endpoint if exposing externally.

License & Author
----------------
Created by the repository architect. Adapt and extend as needed.
