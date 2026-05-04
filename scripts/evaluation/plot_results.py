import os
import matplotlib.pyplot as plt
import pandas as pd

RESULT_DIR = "results/evaluation"
os.makedirs(RESULT_DIR, exist_ok=True)

summary = pd.read_csv(f"{RESULT_DIR}/final_summary_results_v2.csv")

# -----------------------------
# 1. Storage comparison
# -----------------------------
storage_labels = ["Original halfvec", "Quantized smallint[] + scale"]
storage_values = [4100.00, 2912.13]

plt.figure(figsize=(7, 5))
plt.bar(storage_labels, storage_values)
plt.ylabel("Average bytes per vector")
plt.title("Storage Cost per Vector Representation")
plt.xticks(rotation=15, ha="right")

for i, v in enumerate(storage_values):
    plt.text(i, v + 50, f"{v:.0f}", ha="center")

plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/report_storage_comparison.png", dpi=300)
plt.close()

# -----------------------------
# 2. Main latency comparison
# -----------------------------
main = []

for method in ["exact_index_enabled", "exact_no_index"]:
    row = summary[summary["method"] == method].iloc[0]
    main.append((method, row["avg_latency_ms"]))

for method in ["compact_approx", "compact_rerank"]:
    row = summary[(summary["method"] == method) & (summary["candidate_k"] == 20)].iloc[0]
    main.append((method + "_k20", row["avg_latency_ms"]))

labels = [x[0] for x in main]
values = [x[1] for x in main]

plt.figure(figsize=(8, 5))
plt.bar(labels, values)
plt.ylabel("Average latency (ms)")
plt.title("Average Query Latency by Retrieval Method")
plt.xticks(rotation=25, ha="right")

for i, v in enumerate(values):
    plt.text(i, v + 20, f"{v:.0f}", ha="center")

plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/report_latency_comparison.png", dpi=300)
plt.close()

# -----------------------------
# 3. Accuracy comparison
# -----------------------------
accuracy_rows = []

for method in ["exact_index_enabled", "exact_no_index"]:
    row = summary[summary["method"] == method].iloc[0]
    accuracy_rows.append((method, row["avg_recall_at_5"], row["avg_same_label_at_5"]))

for method in ["compact_approx", "compact_rerank"]:
    row = summary[(summary["method"] == method) & (summary["candidate_k"] == 20)].iloc[0]
    accuracy_rows.append((method + "_k20", row["avg_recall_at_5"], row["avg_same_label_at_5"]))

labels = [x[0] for x in accuracy_rows]
recall = [x[1] for x in accuracy_rows]
same_label = [x[2] for x in accuracy_rows]

x = range(len(labels))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar([i - width / 2 for i in x], recall, width=width, label="Recall@5")
plt.bar([i + width / 2 for i in x], same_label, width=width, label="Same Label@5")

plt.xticks(x, labels, rotation=25, ha="right")
plt.ylabel("Score")
plt.title("Retrieval Quality by Method")
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/report_accuracy_comparison.png", dpi=300)
plt.close()

# -----------------------------
# 4. AdaptVec speedup plot
# Based on your measured output:
# Exact filtered baseline = 891.052 ms
# AdaptVec = 203.033 ms
# -----------------------------
adapt_labels = ["Exact filtered baseline", "pg_adaptvec"]
adapt_values = [891.052, 203.033]

plt.figure(figsize=(7, 5))
plt.bar(adapt_labels, adapt_values)
plt.ylabel("Execution time (ms)")
plt.title("pg_adaptvec Filtered Retrieval Speedup")

for i, v in enumerate(adapt_values):
    plt.text(i, v + 20, f"{v:.0f}", ha="center")

plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/report_adaptvec_speedup.png", dpi=300)
plt.close()

print("Generated report figures:")
print(f"{RESULT_DIR}/report_storage_comparison.png")
print(f"{RESULT_DIR}/report_latency_comparison.png")
print(f"{RESULT_DIR}/report_accuracy_comparison.png")
print(f"{RESULT_DIR}/report_adaptvec_speedup.png")
