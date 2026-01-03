# ==========================================
# CELL 4: EMBEDDING AND CLUSTERING
# ==========================================

def embed_and_cluster(self):
    """
    Step 3: Semantic Embedding & Unsupervised Clustering.
    Vectorizes text and groups similar reviews (Failure Mode Discovery).
    """
    print(">>> [3/6] Generating Embeddings & Clusters...")

    # 3.1 Encode
    self.embeddings = self.encoder.encode(
        self.df['cleaned_text'].tolist(),
        show_progress_bar=True
    )

    # 3.2 K-Means Clustering
    kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init='auto')
    self.df['cluster_id'] = kmeans.fit_predict(self.embeddings)

    # 3.3 PCA for Visualization (2D Coordinates)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(self.embeddings)
    self.df['viz_x'] = coords[:, 0]
    self.df['viz_y'] = coords[:, 1]

    print(f"    Clustering Complete. Grouped into {self.n_clusters} themes.")

# Attach method to the class dynamically
QualityIntelligenceEngine.embed_and_cluster = embed_and_cluster
