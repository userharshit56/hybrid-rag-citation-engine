import json
from app.retrieval import HybridRetriever

def run_evaluation(dataset_path: str = "eval/test_dataset.json", k: int = 4):
    retriever = HybridRetriever()
    with open(dataset_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    hits = 0
    mrr_total = 0.0

    for item in test_cases:
        results = retriever.search(item["question"], top_k=k)
        found_rank = None

        for rank, doc in enumerate(results, start=1):
            if (doc["metadata"]["source"] == item["expected_source"] and 
                doc["metadata"]["page"] == item["expected_page"]):
                found_rank = rank
                break

        if found_rank:
            hits += 1
            mrr_total += 1.0 / found_rank

    total = len(test_cases)
    hit_rate = (hits / total) * 100 if total > 0 else 0
    mrr = mrr_total / total if total > 0 else 0

    print(f"--- Retrieval Evaluation Results (Top-{k}) ---")
    print(f"Total Queries: {total}")
    print(f"Hit Rate@{k}: {hit_rate:.2f}%")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.3f}")

if __name__ == "__main__":
    run_evaluation()