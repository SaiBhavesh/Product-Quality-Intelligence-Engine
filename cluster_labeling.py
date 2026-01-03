# ==========================================
# CELL 5: AUTOMATIC CLUSTER LABELING
# ==========================================

def label_clusters(self):
    """
    Step 4: Auto-labeling clusters using KeyBERT.
    Extracts the 'theme' of each cluster (e.g., 'Battery', 'Delivery').
    """
    print(">>> [4/6] Auto-Labeling Cluster Themes (KeyBERT)...")

    for cid in sorted(self.df['cluster_id'].unique()):
        # Aggregate all text in this cluster to find the common theme
        cluster_mask = self.df['cluster_id'] == cid
        cluster_text = " ".join(self.df[cluster_mask]['cleaned_text'].tolist())

        # Extract top keywords (MMR used for diversity)
        keywords = self.kw_model.extract_keywords(
            cluster_text,
            keyphrase_ngram_range=(1, 2),
            stop_words='english',
            use_mmr=True,
            diversity=0.6,
            top_n=3
        )

        # Join keywords into a readable string: e.g., "battery life / charging"
        theme_label = " / ".join([kw[0] for kw in keywords])
        self.cluster_themes[int(cid)] = theme_label
        print(f"    Cluster {cid}: {theme_label}")

    # Map themes back to dataframe
    self.df['cluster_theme'] = self.df['cluster_id'].map(self.cluster_themes)

# Attach method to the class dynamically
QualityIntelligenceEngine.label_clusters = label_clusters
