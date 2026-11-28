
# ============================================================
# 11.15 - ERROR ANALYSIS FROM EXISTING RETRIEVAL CACHE
# No new retrieval calls, no Qwen, no model inference
# ============================================================

CONFIGS = {
    "A - Operational": (0.15, 0.50, 0.35),
    "B - Grid Search": (0.15, 0.25, 0.60)
}

def rank_cached_docs(docs, weights):
    wf, wb, wm = weights

    return sorted(
        docs,
        key=lambda d: (
            wf * float(d.get("faiss_score", 0))
            + wb * float(d.get("bm25_score", 0))
            + wm * float(d.get("metadata_score", 0))
        ),
        reverse=True
    )

def is_annotated(doc, relevant_pages):
    year = int(doc.get("year", -1))
    page = int(doc.get("page", -1))
    return page in relevant_pages.get(year, [])

failed_cases = []

for case_id, data in weight_retrieval_cache.items():
    ranked_b = rank_cached_docs(
        data["docs"],
        CONFIGS["B - Grid Search"]
    )

    if not any(
        is_annotated(d, data["relevant_pages"])
        for d in ranked_b[:5]
    ):
        failed_cases.append(case_id)

print("CASES WITHOUT AN ANNOTATED PAGE IN B TOP 5:",
      len(failed_cases))

for case_id in failed_cases[:10]:

    data = weight_retrieval_cache[case_id]

    print("\n" + "=" * 85)
    print("CASE:", case_id)
    print("QUESTION:", data["query"])
    print("TARGET YEARS:", data["target_years"])
    print("ANNOTATED PAGES:", data["relevant_pages"])

    for config_name, weights in CONFIGS.items():

        ranked = rank_cached_docs(data["docs"], weights)

        print("\n", config_name)

        for rank, doc in enumerate(ranked[:5], start=1):

            relevant = is_annotated(
                doc, data["relevant_pages"]
            )

            excerpt = " ".join(
                str(doc.get("text", "")).split()
            )[:350]

            print(
                f"\n{rank}. "
                f"Year={doc.get('year')} | "
                f"Page={doc.get('page')} | "
                f"Section={doc.get('section')} | "
                f"Annotated={relevant}"
            )

            print("TEXT:", excerpt)

print("\nANALYSIS COMPLETED")
