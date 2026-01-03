# ==========================================
# CELL 3: SENTIMENT & ANOMALY DETECTION
# ==========================================

def run_sentiment_analysis(self):
    """
    Step 2: Transformer-based Sentiment & Anomaly Detection.
    Identifies Sarcasm and Potential Fake Reviews.
    """
    print(">>> [2/6] Running RoBERTa Sentiment Analysis...")

    # 2.1 Batch Inference
    texts = self.df['cleaned_text'].tolist()
    results = self.sentiment_pipe(texts)

    labels = []
    scores = []

    label_map = {'LABEL_0': 'Negative', 'LABEL_1': 'Neutral', 'LABEL_2': 'Positive'}

    for res in results:
        labels.append(label_map.get(res['label'], 'Neutral'))
        scores.append(res['score'])

    self.df['sentiment_label'] = labels
    self.df['sentiment_score'] = scores

    # 2.2 Anomaly Detection Logic
    def flag_anomaly(row):
        rating = row['rating_clean']
        sentiment = row['sentiment_label']

        # Sarcasm: Positive Sentiment but Low Rating (1-2 stars)
        if sentiment == 'Positive' and rating <= 2:
            return "Sarcasm Detected"

        # Fake Review: Negative Sentiment but High Rating (4-5 stars)
        elif sentiment == 'Negative' and rating >= 4:
            return "Potential Fake Review"

        return "Normal"

    self.df['anomaly_flag'] = self.df.apply(flag_anomaly, axis=1)

    anomalies = self.df[self.df['anomaly_flag'] != 'Normal']
    print(f"    Sentiment Complete. Found {len(anomalies)} anomalies.")

# Attach method to the class dynamically
QualityIntelligenceEngine.run_sentiment_analysis = run_sentiment_analysis
