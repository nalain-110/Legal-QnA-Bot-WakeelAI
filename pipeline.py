import pandas as pd
import numpy as np
import faiss
import pickle
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

def load_dataset(path="legal_qna_dataset.csv"):
    df = pd.read_csv(path)
    print(f"[1] Dataset loaded: {df.shape[0]} QnA pairs")
    print(f"    Columns: {list(df.columns)}")
    return df

def clean_text(text):
    """Clean and normalize text - same logic as HadithBot"""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(df):
    df['cleaned_question'] = df['question'].apply(clean_text)
    df['cleaned_answer']   = df['answer'].apply(clean_text)
    df['combined_text'] = df['cleaned_question'] + ' ' + df['cleaned_answer']
    print(f"[2] Preprocessing done. Sample:")
    print(f"    Q: {df['cleaned_question'].iloc[0][:80]}...")
    return df

def build_embeddings(df):
    print("[3] Building embeddings (TF-IDF vectorizer)...")
    vectorizer = TfidfVectorizer(
        max_features=1024,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1
    )
    embeddings = vectorizer.fit_transform(df['combined_text'].values)
    embeddings = normalize(embeddings, norm='l2').toarray()
    embeddings = np.array(embeddings, dtype='float32')
    print(f"    Embeddings shape: {embeddings.shape}")
    return embeddings, vectorizer

def build_faiss_index(embeddings):
    """IndexFlatL2 = Euclidean distance - same as HadithBot"""
    dimensions = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dimensions)
    faiss_index.add(embeddings)
    print(f"[4] FAISS index built")
    print(f"    Dimensions: {dimensions}")
    print(f"    Total vectors indexed: {faiss_index.ntotal}")
    return faiss_index

def save_artifacts(faiss_index, vectorizer, embeddings, df, path="."):
    faiss.write_index(faiss_index, os.path.join(path, "wakeel_faiss.index"))
    np.save(os.path.join(path, "wakeel_embeddings.npy"), embeddings)
    with open(os.path.join(path, "wakeel_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    df.to_csv(os.path.join(path, "wakeel_processed.csv"), index=False)
    print(f"[5] Artifacts saved:")
    print(f"    - wakeel_faiss.index")
    print(f"    - wakeel_embeddings.npy")
    print(f"    - wakeel_vectorizer.pkl")
    print(f"    - wakeel_processed.csv")

def load_artifacts(path="."):
    faiss_index = faiss.read_index(os.path.join(path, "wakeel_faiss.index"))
    embeddings  = np.load(os.path.join(path, "wakeel_embeddings.npy"))
    with open(os.path.join(path, "wakeel_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    df = pd.read_csv(os.path.join(path, "wakeel_processed.csv"))
    return faiss_index, vectorizer, embeddings, df

def search_legal_qna(query, faiss_index, vectorizer, df, top_k=3):
    cleaned_query = clean_text(query)
    query_vec = vectorizer.transform([cleaned_query])
    query_vec = normalize(query_vec, norm='l2').toarray()
    query_vec = np.array(query_vec, dtype='float32')

    distances, indices = faiss_index.search(query_vec, top_k)

    results = []
    for i in range(top_k):
        idx = indices[0][i]
        dist = distances[0][i]
        row = df.iloc[idx]
        results.append({
            "rank":          i + 1,
            "distance":      round(float(dist), 4),
            "question":      row['question'],
            "answer":        row['answer'],
            "category":      row['category'],
            "law_reference": row['law_reference'],
        })
    return results

if __name__ == "__main__":
    BASE = os.path.dirname(os.path.abspath(__file__))

    df = load_dataset(os.path.join(BASE, "legal_qna_dataset.csv"))
    df = preprocess(df)
    embeddings, vectorizer = build_embeddings(df)
    faiss_index = build_faiss_index(embeddings)
    save_artifacts(faiss_index, vectorizer, embeddings, df, path=BASE)

    print("\n" + "="*60)
    print("PIPELINE COMPLETE — Testing search:")
    print("="*60)

    test_queries = [
        "my landlord wants to throw me out",
        "I was fired from my job",
        "divorce rights for women",
        "someone is harassing me online",
        "how to file FIR",
    ]

    for q in test_queries:
        print(f"\nQuery: '{q}'")
        results = search_legal_qna(q, faiss_index, vectorizer, df, top_k=1)
        r = results[0]
        print(f"  ► Category: {r['category']}")
        print(f"  ► Matched Q: {r['question']}")
        print(f"  ► Answer: {r['answer'][:100]}...")
        print(f"  ► Law: {r['law_reference']}")
        print(f"  ► Distance: {r['distance']}")
