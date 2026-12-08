import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

os.makedirs("figures", exist_ok=True)


def draw_methodology_diagram():
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, color="#E8F0FE", edge="#1A73E8", fontsize=8.5, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor=edge, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold" if bold else "normal", color="#1F2937"
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#374151", lw=1.4)
        )

    # Inputs
    box(0.2, 3.8, 2.0, 0.9, "Natural Language\nQuery (q)", "#E6F4EA", "#1E8E3E", bold=True)
    box(0.2, 2.1, 2.0, 1.0, "Candidate Pool (C)\n5 Multimodal Docs\n(Pages + OCR Text)", "#E6F4EA", "#1E8E3E", bold=True)
    box(0.2, 0.5, 2.0, 0.9, "Sparse Lexical\nIndex (BM25)", "#FEF7E0", "#F9AB00", bold=True)

    # Encoders
    box(2.7, 3.8, 2.1, 0.9, "Dual Text Encoder\nRoBERTa-base (768d)\n+ CLIP-Text (512d)", "#E8F0FE", "#1A73E8")
    box(2.7, 2.6, 2.1, 0.85, "Visual Stream\nCLIP-ViT-B/32\nPage Tokens [P x 512]", "#E8F0FE", "#1A73E8")
    box(2.7, 1.5, 2.1, 0.85, "Textual Stream\nRoBERTa-base\nChunk Tokens [C x 768]", "#E8F0FE", "#1A73E8")

    # Projection + Modality Embeddings
    box(5.3, 3.8, 1.8, 0.9, "Query Projection\nh_q in R^256", "#F3E8FD", "#8430CE")
    box(5.3, 2.05, 1.8, 1.35, "Shared Projection\n+ Modality Emb.\nMultimodal Tokens\n[(P+C) x 256]", "#F3E8FD", "#8430CE")

    # Cross-Attention Fusion
    box(7.55, 2.55, 1.75, 1.65, "Multi-Head\nCross-Attention\n(4 Heads) + FFN\nZ_{q, c_i} in R^256", "#FCE8E6", "#D93025", bold=True)

    # Scoring & Output
    box(7.55, 0.5, 1.75, 0.9, "Normalized BM25\nPrior Gate (alpha)", "#FEF7E0", "#F9AB00")
    box(9.65, 2.1, 1.2, 1.5, "Hybrid Score\nS(q, c_i)\n&\nRanked List\n(Rank 1..5)", "#E6F4EA", "#137333", bold=True)

    # Arrows
    arrow(2.25, 4.25, 2.65, 4.25)
    arrow(2.25, 2.85, 2.65, 3.0)
    arrow(2.25, 2.35, 2.65, 1.95)
    arrow(4.85, 4.25, 5.25, 4.25)
    arrow(4.85, 3.0, 5.25, 2.95)
    arrow(4.85, 1.95, 5.25, 2.45)
    arrow(7.15, 4.25, 7.5, 3.7)
    arrow(7.15, 2.75, 7.5, 3.1)
    arrow(9.35, 3.35, 9.6, 3.05)
    arrow(2.25, 0.95, 7.5, 0.95)
    arrow(9.35, 0.95, 10.25, 2.05)

    ax.text(5.5, 4.98, "End-to-End Dual-Stream Multimodal Cross-Attention Ranking Pipeline (VisDoM)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#111827")
    plt.tight_layout()
    plt.savefig("methodology.png", dpi=300, bbox_inches="tight")
    plt.savefig("figures/methodology.png", dpi=300, bbox_inches="tight")
    plt.close()


def draw_results_charts():
    # Chart 1: Baselines vs Proposed vs Ablations
    methods = [
        "Text-Only\n(Ablation)",
        "Visual-Only\n(Ablation)",
        "Zero-Shot\nCLIP",
        "No Cross-Attn\n(Bi-Encoder)",
        "BM25\n(Sparse)",
        "Proposed\nFull Model",
    ]
    r1 = [21.70, 36.36, 58.36, 69.50, 75.37, 81.52]
    mrr = [47.38, 59.35, 73.39, 81.24, 83.61, 89.25]
    ndcg5 = [60.30, 69.45, 79.98, 85.94, 87.63, 91.98]

    x = np.arange(len(methods))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=300)
    b1 = ax.bar(x - w, r1, w, label="Recall@1 (%)", color="#1A73E8")
    b2 = ax.bar(x, mrr, w, label="MRR (%)", color="#34A853")
    b3 = ax.bar(x + w, ndcg5, w, label="nDCG@5 (%)", color="#F9AB00")

    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("VisDoM Test Set Performance: Baselines, Ablations & Proposed Model (n=341)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig("figures/results_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chart 2: Per-Domain Breakdown
    domains = ["PaperTab\n(Tables)", "SPIQA\n(Fig/Tab/Txt)", "SciGraphQA\n(Charts)", "FetaTab\n(Tables)", "SlideVQA\n(Multi-Slide)"]
    d_r1 = [96.49, 95.45, 90.16, 88.46, 45.78]
    d_mrr = [98.25, 97.16, 94.81, 93.33, 68.05]
    d_r3 = [100.00, 97.73, 100.00, 98.08, 89.16]

    x2 = np.arange(len(domains))
    fig, ax = plt.subplots(figsize=(8.8, 4.0), dpi=300)
    b1 = ax.bar(x2 - w, d_r1, w, label="Recall@1 (%)", color="#1A73E8")
    b2 = ax.bar(x2, d_mrr, w, label="MRR (%)", color="#34A853")
    b3 = ax.bar(x2 + w, d_r3, w, label="Recall@3 (%)", color="#9334E6")

    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Per-Modality Retrieval Performance of Proposed Model Across VisDoM Subsets", fontsize=11, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(domains, fontsize=9)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig("figures/domain_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close()


def inspect_examples():
    with open("cache/error_cases.json", "r", encoding="utf-8") as f:
        errors = json.load(f)
    with open("cache/qualitative_wins.json", "r", encoding="utf-8") as f:
        wins = json.load(f)

    print("=== TOP 4 REPRESENTATIVE ERROR CASES ===")
    seen_subsets = set()
    shown = 0
    for e in errors:
        if e["subset"] not in seen_subsets or shown < 4:
            seen_subsets.add(e["subset"])
            shown += 1
            print(f"\n[{shown}] Subset: {e['subset']} | Sample ID: {e['sample_id']}")
            print(f"    Question : {e['question']}")
            print(f"    Gold Doc : {e['gold_doc']} (Assigned Rank: {e['gold_rank']}, Prob: {e['gold_prob']})")
            print(f"    Top-1 Pred: {e['predicted_top1']} (Prob: {e['top1_prob']})")
        if shown >= 4:
            break

    print("\n=== TOP 2 QUALITATIVE SUCCESS CASES ===")
    for i, w in enumerate(wins[:2], 1):
        print(f"\n[{i}] Subset: {w['subset']} | Sample ID: {w['sample_id']}")
        print(f"    Question : {w['question']}")
        print(f"    Gold Doc : {w['gold_doc']} (Rank 1, Confidence: {w['top1_prob']})")


if __name__ == "__main__":
    draw_methodology_diagram()
    draw_results_charts()
    print("Saved methodology.png, figures/results_comparison.png, and figures/domain_breakdown.png")
    inspect_examples()