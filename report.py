# ==========================================
# CELL 6: REPORTING AND EXECUTION
# ==========================================

def export_report(self):
    """
    Step 5: Generate Final Artifacts.
    1. Full enriched CSV.
    2. Management Summary JSON.
    """
    print(">>> [5/6] Exporting Final Reports...")

    # 5.1 Export CSV
    out_csv = "amazon_quality_intelligence_report.csv"
    cols_to_export = [
        'product_name', 'Main_Category', 'Sub_Category', 'rating_clean',
        'cleaned_text', 'sentiment_label', 'sentiment_score',
        'anomaly_flag', 'cluster_id', 'cluster_theme', 'viz_x', 'viz_y'
    ]
    final_cols = [c for c in cols_to_export if c in self.df.columns]
    self.df[final_cols].to_csv(out_csv, index=False)

    # 5.2 Generate JSON Summary
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_reviews": int(len(self.df)),
        "sentiment_distribution": self.df['sentiment_label'].value_counts().to_dict(),
        "anomaly_counts": self.df['anomaly_flag'].value_counts().to_dict(),
        "cluster_insights": []
    }

    # Add details for each cluster
    for cid, theme in self.cluster_themes.items():
        cluster_df = self.df[self.df['cluster_id'] == cid]
        summary["cluster_insights"].append({
            "cluster_id": cid,
            "theme": theme,
            "volume": int(len(cluster_df)),
            "primary_sentiment": cluster_df['sentiment_label'].mode()[0]
        })

    out_json = "management_summary.json"
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"    Success! Files Generated:\n      - {out_csv}\n      - {out_json}")

def run_pipeline(self):
    """Master execution method."""
    self.load_and_clean_data()
    self.run_sentiment_analysis()
    self.embed_and_cluster()
    self.label_clusters()
    self.export_report()
    print(">>> Pipeline Finished Successfully.")

# Attach methods to the class dynamically
QualityIntelligenceEngine.export_report = export_report
QualityIntelligenceEngine.run_pipeline = run_pipeline


# --- EXECUTION ---
DATASET_FILE = 'amazon.csv'
print("Starting Customer Quality Intelligence Engine...")

# Initialize and Run the entire pipeline
engine = QualityIntelligenceEngine(DATASET_FILE, n_clusters=5)
engine.run_pipeline()
