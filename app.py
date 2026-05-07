from flask import Flask, render_template, request, jsonify
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import load_artifacts, search_legal_qna, load_dataset, preprocess, build_embeddings, build_faiss_index, save_artifacts

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))

def initialize():
    index_path = os.path.join(BASE, "wakeel_faiss.index")
    if not os.path.exists(index_path):
        print("Building index for first time...")
        df = load_dataset(os.path.join(BASE, "legal_qna_dataset.csv"))
        df = preprocess(df)
        embeddings, vectorizer = build_embeddings(df)
        faiss_index = build_faiss_index(embeddings)
        save_artifacts(faiss_index, vectorizer, embeddings, df, path=BASE)
        return faiss_index, vectorizer, embeddings, df
    else:
        print("Loading pre-built FAISS index...")
        return load_artifacts(BASE)

faiss_index, vectorizer, embeddings, df = initialize()
print(f"Wakeel AI ready — {faiss_index.ntotal} legal QnA vectors loaded")

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/search", methods=["POST"])
def search():
    data    = request.get_json()
    query   = data.get("query", "").strip()
    top_k   = int(data.get("top_k", 3))

    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    if len(query) < 3:
        return jsonify({"error": "Query too short, please be more specific"}), 400

    try:
        results = search_legal_qna(query, faiss_index, vectorizer, df, top_k=top_k)
        return jsonify({
            "success": True,
            "query":   query,
            "results": results,
            "total":   len(results)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/categories")
def categories():
    cats = df['category'].value_counts().to_dict()
    return jsonify(cats)


@app.route("/api/stats")
def stats():
    return jsonify({
        "total_qna":    int(faiss_index.ntotal),
        "categories":   df['category'].nunique(),
        "vector_dims":  int(embeddings.shape[1]),
        "index_type":   "FAISS IndexFlatL2",
        "embed_model":  "TF-IDF 1024-dim (MiniLM-ready)",
    })


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  ⚖️  Wakeel AI - Legal QnA Bot")
    print("  Running at: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
