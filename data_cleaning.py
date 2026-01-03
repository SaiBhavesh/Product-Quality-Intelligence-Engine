# ==========================================
# CELL 2: DATA CLEANING METHODS
# ==========================================

# Helper function definition must be executed before use
def _clean_text(text):
    """Helper to sanitize text."""
    if not isinstance(text, str):
        return ""
    # Remove special characters but keep punctuation relevant to sentiment
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_clean_data(self):
    """
    Step 1: Data Ingestion & robust cleaning.
    Parses categories, fixes ratings, and handles currency/percentage formatting.
    """
    print(">>> [1/6] Loading & Cleaning Data...")
    self.df = pd.read_csv(self.filepath)
    initial_len = len(self.df)

    # 1.1 Fix Ratings (Handle "4.2", "|", etc.)
    self.df['rating_clean'] = pd.to_numeric(
        self.df['rating'].astype(str).str.replace('|', '', regex=False),
        errors='coerce'
    )

    # 1.2 Clean Text
    self.df['cleaned_text'] = self.df['review_content'].apply(_clean_text)

    # Drop Invalid Rows (Must have text and rating)
    self.df = self.df.dropna(subset=['rating_clean', 'cleaned_text'])

    # 1.3 Parse Hierarchical Categories
    split_cats = self.df['category'].astype(str).str.split('|', expand=True)
    self.df['Main_Category'] = split_cats[0]
    self.df['Sub_Category'] = split_cats[1] if split_cats.shape[1] > 1 else 'General'

    # 1.4 Clean Discount Percentage
    self.df['discount_clean'] = self.df['discount_percentage'].astype(str).str.replace('%', '', regex=False)
    self.df['discount_clean'] = pd.to_numeric(self.df['discount_clean'], errors='coerce').fillna(0)

    print(f"    Data Cleaned. Rows: {initial_len} -> {len(self.df)} (Dropped {initial_len - len(self.df)} invalid rows)")

# Attach method to the class dynamically
QualityIntelligenceEngine._clean_text = staticmethod(_clean_text)
QualityIntelligenceEngine.load_and_clean_data = load_and_clean_data
