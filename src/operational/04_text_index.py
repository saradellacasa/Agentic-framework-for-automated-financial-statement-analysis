
# ==================================================================
# Original notebook cell 48 | 04_text_index
# ==================================================================
print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

embedding_dim = embedding_model.get_sentence_embedding_dimension()

print(f"Embedding model loaded. Dimension: {embedding_dim}")


# ==================================================================
# Original notebook cell 49 | 04_text_index
# ==================================================================
print("\nGenerating embeddings for documents...")
start_time = time.time()

df_kb["embedding_text"] = (
    "ANNO: " + df_kb["year"].astype(str) + "\n" +
    "SEZIONE: " + df_kb["section"].astype(str) + "\n" +
    "TIPO CONTENUTO: " + df_kb["chunk_type"].astype(str) + "\n" +
    "TABELLA: " + df_kb["is_table_like"].astype(str) + "\n" +
    "CONTIENE NUMERI: " + df_kb["has_numbers"].astype(str) + "\n" +
    "PAGINA: " + df_kb["page"].astype(str) + "\n" +
    "TESTO:\n" + df_kb["text"].astype(str)
)

documents = df_kb["embedding_text"].tolist()

doc_embeddings = embedding_model.encode(
    documents,
    show_progress_bar=True
)

doc_embeddings = np.array(doc_embeddings).astype("float32")

embedding_time = time.time() - start_time

print(f"\nEmbeddings generated in {embedding_time:.2f} seconds")
print(f"Embeddings shape: {doc_embeddings.shape}")

# ==================================================================
# Original notebook cell 50 | 04_text_index
# ==================================================================
print("Building FAISS index...")

index = faiss.IndexFlatL2(embedding_dim)

faiss.normalize_L2(doc_embeddings)

index.add(doc_embeddings)

print(f"FAISS index built with {index.ntotal} vectors")

# ==================================================================
# Original notebook cell 51 | 04_text_index
# ==================================================================
def retrieve_documents(query: str, k: int = 5) -> List[Dict]:
    """Recupera i top-k chunk più rilevanti tramite FAISS."""
    k = min(k, index.ntotal)

    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")
    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(query_embedding, k)
    similarities = 1 - distances[0] / 2

    results = []

    for idx, score in zip(indices[0], similarities):
        doc_idx = int(idx)

        doc = df_kb.iloc[doc_idx].to_dict()
        doc["doc_idx"] = doc_idx
        doc["retrieval_score"] = float(score)

        results.append(doc)

    return results

# ==================================================================
# Original notebook cell 52 | 04_text_index
# ==================================================================
def tokenize_for_bm25(text):
    text = normalize_text_for_metadata(text)
    tokens = re.findall(r"[a-zàèéìòù0-9]+", text)
    return tokens


bm25_corpus = df_kb["text"].astype(str).apply(tokenize_for_bm25).tolist()
bm25_index = BM25Okapi(bm25_corpus)

print("BM25 index creato.")
print("Numero documenti BM25:", len(bm25_corpus))

# ==================================================================
# Original notebook cell 53 | 04_text_index
# ==================================================================
def minmax_normalize(scores):
    scores = np.array(scores, dtype=float)

    if len(scores) == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()

    if max_score - min_score == 0:
        return np.ones_like(scores)

    return (scores - min_score) / (max_score - min_score)

def retrieve_documents_bm25(query: str, k: int = 50) -> List[Dict]:
    query_tokens = tokenize_for_bm25(query)
    scores = bm25_index.get_scores(query_tokens)

    k = min(k, len(scores))
    top_indices = np.argsort(scores)[::-1][:k]

    top_scores = scores[top_indices]
    normalized_scores = minmax_normalize(top_scores)

    results = []

    for idx, raw_score, norm_score in zip(
        top_indices,
        top_scores,
        normalized_scores
    ):
        doc_idx = int(idx)

        doc = df_kb.iloc[doc_idx].to_dict()
        doc["doc_idx"] = doc_idx
        doc["bm25_score_raw"] = float(raw_score)
        doc["bm25_score"] = float(norm_score)

        results.append(doc)

    return results
