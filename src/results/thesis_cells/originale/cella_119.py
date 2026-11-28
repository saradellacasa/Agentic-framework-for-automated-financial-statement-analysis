
# ============================================================
# 11.V1 - INDEPENDENT VALIDATION RETRIEVAL CACHE
# 30 queries | No OCR, chunking or embedding recomputation
# ============================================================

import pandas as pd

# Use the independent human-reviewed validation set loaded immediately above.
validation_cases = reviewed.copy()
assert len(validation_cases) == 30
assert len(df_kb) > 0
assert callable(retrieve_documents_smart_v2)
assert callable(detect_query_intent_v2)

VALIDATION_FULL_K = len(df_kb)

# Preserve previously completed queries if execution stops
if "validation_retrieval_cache" not in globals():
    validation_retrieval_cache = {}

print("VALIDATION QUERIES:", len(validation_cases))
print("KB CHUNKS:", VALIDATION_FULL_K)

for i, row in validation_cases.iterrows():

    case_id = str(row["id"])
    query = str(row["query"])
    years = [int(y) for y in row["target_years"]]

    # Update annotations even for already cached queries
    if case_id in validation_retrieval_cache:
        validation_retrieval_cache[case_id]["relevant_pages"] = (
            row["relevant_pages"]
        )
        print(f"[{i+1:02d}/30] {case_id} already cached")
        continue

    print(
        f"[{i+1:02d}/30] {case_id} | {years}",
        flush=True
    )

    intent_info = detect_query_intent_v2(query)

    docs = retrieve_documents_smart_v2(
        query=query,
        k=VALIDATION_FULL_K,
        candidate_k=VALIDATION_FULL_K,
        faiss_weight=0.30,
        bm25_weight=0.55,
        metadata_weight=0.15,
        intent_info=intent_info
    )

    docs = [
        d for d in docs
        if int(d.get("year", -1)) in years
    ]

    validation_retrieval_cache[case_id] = {
        "query": query,
        "target_years": years,
        "relevant_pages": row["relevant_pages"],
        "source_family": row["source_family"],
        "query_style": row["query_style"],
        "docs": docs
    }

print("\nVALIDATION CACHE COMPLETED")
print("Queries cached:", len(validation_retrieval_cache))

assert len(validation_retrieval_cache) == 30
