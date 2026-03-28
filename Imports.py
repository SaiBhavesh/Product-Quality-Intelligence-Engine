# ==========================================
# CELL 1: IMPORTS & CLASS DEFINITION (INIT)
# ==========================================
import pandas as pd
import numpy as np
import re
import json
import warnings
from datetime import datetime

# ML Imports
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Suppress warnings
warnings.filterwarnings("ignore")

class QualityIntelligenceEngine:
    """
    End-to-end pipeline for processing unstructured customer reviews.
    """
    def __init__(self, filepath, n_clusters=5):
        self.filepath = '/content/amazon.csv' # Note: Hardcoded path for Colab/Jupyter compatibility
        self.n_clusters = n_clusters
        self.df = None
        self.embeddings = None
        self.cluster_themes = {}

        # Initialize Models (This downloads the necessary Transformer and SBERT models)
        print(">>> [INIT] Initializing AI Models (this may take a moment)...")
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment",
            tokenizer="cardiffnlp/twitter-roberta-base-sentiment",
            max_length=512,
            truncation=True,
            device=-1 # Use CPU; change to 0 for GPU
        )
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.kw_model = KeyBERT(model='all-MiniLM-L6-v2')
        print(">>> [INIT] Models Ready.")
