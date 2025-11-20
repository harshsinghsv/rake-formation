# data_loader.py
# Helper to (re)create TF-IDF artifacts from the CSV if missing.
import pandas as pd
import pickle
import io
from sklearn.feature_extraction.text import TfidfVectorizer
import os

CSV_SAMPLE = "cmo_locations.csv"  # put your CSV here or update path
ARTIFACT_DIR = "rag_artifacts"
TFIDF_PATH = os.path.join(ARTIFACT_DIR, "tfidf_vectorizer.pkl")
DF_PATH = os.path.join(ARTIFACT_DIR, "warehouse_df.pkl")

def load_csv(path=CSV_SAMPLE):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    # normalize text columns
    for c in ['region','branch_office','warehouse_name','nearest_station','contact']:
        if c in df.columns:
            df[c] = df[c].astype(str)
    return df

def make_doc_text(df):
    def f(row):
        parts = []
        for col in ['branch_office','warehouse_name','nearest_station','region']:
            if col in df.columns and pd.notna(row.get(col)):
                parts.append(str(row.get(col)))
        return " | ".join(parts)
    return df.apply(f, axis=1)

def build_artifacts(csv_path=CSV_SAMPLE):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    df = load_csv(csv_path)
    df['doc_text'] = make_doc_text(df)
    vectorizer = TfidfVectorizer(strip_accents='unicode', stop_words='english', ngram_range=(1,2))
    X = vectorizer.fit_transform(df['doc_text'])
    with open(TFIDF_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(DF_PATH, 'wb') as f:
        pickle.dump(df, f)
    print("Artifacts saved:", TFIDF_PATH, DF_PATH)
    return df, vectorizer, X

if __name__ == "__main__":
    # Build artifacts if csv exists
    if not os.path.exists(CSV_SAMPLE):
        print("Place your CSV as", CSV_SAMPLE)
    else:
        build_artifacts(CSV_SAMPLE)
