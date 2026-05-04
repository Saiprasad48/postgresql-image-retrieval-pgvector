import pandas as pd

df = pd.read_csv("results/evaluation/final_summary_results_v2.csv")

# Keep only relevant rows
df = df[["method", "candidate_k", "avg_latency_ms", "avg_recall_at_5", "top1_match_rate"]]

print("\\begin{tabular}{l c c c c}")
print("\\hline")
print("Method & candidate\\_k & Latency (ms) & Recall@5 & Top1 \\\\")
print("\\hline")

for _, row in df.iterrows():
    method = row["method"]
    ck = row["candidate_k"] if row["candidate_k"] != "" else "-"
    latency = f"{row['avg_latency_ms']:.2f}"
    recall = f"{row['avg_recall_at_5']:.2f}"
    top1 = f"{row['top1_match_rate']:.2f}"

    print(f"{method} & {ck} & {latency} & {recall} & {top1} \\\\")

print("\\hline")
print("\\end{tabular}")
