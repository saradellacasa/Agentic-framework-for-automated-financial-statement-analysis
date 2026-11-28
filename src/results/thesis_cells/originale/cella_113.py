# ============================================================
# REFRESH CACHE SOLO C20 / C22 / C24
# ============================================================

for test_id in ["C20", "C22", "C24"]:

    row = weight_calibration_cases[
        weight_calibration_cases["id"] == test_id
    ].iloc[0]

    query = row["query"]

    target_years = [
        int(y)
        for y in row["target_years"]
    ]

    intent_info = detect_query_intent_v2(query)

    docs = retrieve_documents_smart_v2(
        query=query,
        k=FULL_K,
        candidate_k=FULL_K,
        faiss_weight=0.30,
        bm25_weight=0.55,
        metadata_weight=0.15,
        intent_info=intent_info
    )

    docs = [
        d for d in docs
        if int(d.get("year")) in target_years
    ]

    weight_retrieval_cache[test_id] = {
        "query": query,
        "target_years": target_years,
        "relevant_pages": row["relevant_pages"],
        "source_family": row["source_family"],
        "query_style": row["query_style"],
        "docs": docs
    }

print("Cache aggiornata: C20, C22, C24")