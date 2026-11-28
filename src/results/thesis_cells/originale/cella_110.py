# ============================================================
# 11.8 FULL-K RETRIEVAL CACHE FOR WEIGHT CALIBRATION
# ============================================================

FULL_K = len(df_kb)

weight_retrieval_cache = {}

print("FULL_K:", FULL_K)
print("Query:", len(weight_calibration_cases))


for i, row in weight_calibration_cases.iterrows():

    test_id = row["id"]
    query = row["query"]
    target_years = [int(y) for y in row["target_years"]]

    print(
        f"[{i+1:02d}/{len(weight_calibration_cases)}] "
        f"{test_id} | {target_years}"
    )

    intent_info = detect_query_intent_v2(query)

    # --------------------------------------------------------
    # FULL-K:
    # recuperiamo tutta la KB una sola volta.
    # I pesi qui NON vengono calibrati:
    # servono solo a far girare retrieve_documents_smart_v2.
    # --------------------------------------------------------

    docs = retrieve_documents_smart_v2(
        query=query,
        k=FULL_K,
        candidate_k=FULL_K,
        faiss_weight=0.30,
        bm25_weight=0.55,
        metadata_weight=0.15,
        intent_info=intent_info
    )

    # Ground-truth temporal scope:
    # durante la calibrazione dei weights NON usiamo il router.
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


# ============================================================
# SANITY CHECK
# Ogni gruppo di pagine rilevanti deve essere presente
# nel FULL-K scope.
# ============================================================

audit = []

for test_id, data in weight_retrieval_cache.items():

    retrieved = {
        (
            int(d.get("year")),
            int(d.get("page"))
        )
        for d in data["docs"]
    }

    expected = {
        (int(year), int(page))
        for year, pages in data["relevant_pages"].items()
        for page in pages
    }

    missing = sorted(expected - retrieved)

    audit.append({
        "id": test_id,
        "n_docs": len(data["docs"]),
        "expected_pages": len(expected),
        "missing_pages": missing,
        "all_found": len(missing) == 0
    })


df_weight_cache_audit = pd.DataFrame(audit)

print("\n" + "=" * 90)
print("FULL-K CACHE COMPLETATA")
print("=" * 90)

print(
    "Query:",
    len(weight_retrieval_cache)
)

print(
    "Tutti i relevant groups presenti:",
    df_weight_cache_audit["all_found"].all()
)

display(df_weight_cache_audit)

assert df_weight_cache_audit["all_found"].all(), (
    "Alcune relevant pages non sono presenti nel FULL-K retrieval."
)