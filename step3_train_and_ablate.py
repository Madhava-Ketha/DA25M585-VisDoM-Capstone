import json
import os
import random
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from rank_bm25 import BM25Okapi
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = "cache"
IMG_CACHE_DIR = os.path.join(CACHE_DIR, "page_images")
EMB_CACHE_PATH = os.path.join(CACHE_DIR, "multimodal_doc_features.pt")
MAX_PAGES = 6
D_MODEL = 256


def safe_filename(subset, doc_name):
    return re.sub(r'[<>:"/\\|?*]', "_", f"{subset}__{doc_name}")


def compute_metrics(ranks):
    ranks = np.array(ranks, dtype=np.float64)
    return {
        "Recall@1": round(float(np.mean(ranks <= 1)) * 100, 2),
        "Recall@2": round(float(np.mean(ranks <= 2)) * 100, 2),
        "Recall@3": round(float(np.mean(ranks <= 3)) * 100, 2),
        "MRR": round(float(np.mean(1.0 / ranks)) * 100, 2),
        "nDCG@3": round(float(np.mean(np.where(ranks <= 3, 1.0 / np.log2(ranks + 1.0), 0.0))) * 100, 2),
        "nDCG@5": round(float(np.mean(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0))) * 100, 2),
    }


@torch.no_grad()
def precompute_features(splits, doc_texts):
    """Extract page-level visual features (CLIP-ViT) & chunk-level text features (RoBERTa) once."""
    if os.path.exists(EMB_CACHE_PATH):
        print(f"Loading cached multimodal features from {EMB_CACHE_PATH}...")
        return torch.load(EMB_CACHE_PATH, map_location="cpu", weights_only=False)

    print("Pre-extracting Visual (CLIP-ViT-B/32) & Text (RoBERTa-base) representations...")
    clip_name = "openai/clip-vit-base-patch32"
    clip_proc = CLIPProcessor.from_pretrained(clip_name)
    clip_model = CLIPModel.from_pretrained(clip_name).to(DEVICE).eval()

    rob_name = "roberta-base"
    rob_tok = AutoTokenizer.from_pretrained(rob_name)
    rob_model = AutoModel.from_pretrained(rob_name).to(DEVICE).eval()

    all_records = splits["train"] + splits["val"] + splits["test"]
    unique_docs = sorted({(r["subset"], c) for r in all_records for c in r["candidates"]})
    unique_queries = sorted({r["question"] for r in all_records})

    doc_vis_feats = {}   # key -> Tensor [MAX_PAGES, 512]
    doc_vis_mask = {}    # key -> BoolTensor [MAX_PAGES] (True = valid page)
    doc_txt_feats = {}   # key -> Tensor [4, 768] (up to 4 chunks of 256 tokens)
    doc_txt_mask = {}    # key -> BoolTensor [4]

    for subset, doc_name in tqdm(unique_docs, desc="Extracting Doc Visual + Text Features"):
        key = f"{subset}::{doc_name}"
        img_prefix = os.path.join(IMG_CACHE_DIR, safe_filename(subset, doc_name))

        # 1. Visual pages [MAX_PAGES, 512]
        page_imgs = []
        for pno in range(MAX_PAGES):
            p_path = f"{img_prefix}_p{pno}.jpg"
            if os.path.exists(p_path):
                page_imgs.append(Image.open(p_path).convert("RGB"))

        vis_pad = torch.zeros(MAX_PAGES, 512)
        vis_m = torch.zeros(MAX_PAGES, dtype=torch.bool)
        if page_imgs:
            v_in = clip_proc(images=page_imgs, return_tensors="pt").to(DEVICE)
            v_out = clip_model.get_image_features(**v_in)
            if not isinstance(v_out, torch.Tensor):
                v_out = v_out.pooler_output
            v_out = F.normalize(v_out, dim=-1).cpu()
            n_p = v_out.size(0)
            vis_pad[:n_p] = v_out
            vis_m[:n_p] = True
        doc_vis_feats[key] = vis_pad
        doc_vis_mask[key] = vis_m

        # 2. Document text chunks [4, 768]
        raw_text = doc_texts.get(key, "").strip()
        txt_pad = torch.zeros(4, 768)
        txt_m = torch.zeros(4, dtype=torch.bool)
        if raw_text:
            words = raw_text.split()
            chunks = [" ".join(words[i:i + 180]) for i in range(0, min(len(words), 720), 180)]
            t_in = rob_tok(
                chunks, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(DEVICE)
            t_out = rob_model(**t_in).last_hidden_state
            attn = t_in["attention_mask"].unsqueeze(-1).float()
            pooled = (t_out * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1e-6)
            pooled = F.normalize(pooled, dim=-1).cpu()
            n_c = pooled.size(0)
            txt_pad[:n_c] = pooled
            txt_m[:n_c] = True
        doc_txt_feats[key] = txt_pad
        doc_txt_mask[key] = txt_m

    # 3. Query embeddings (both RoBERTa 768-d and CLIP-Text 512-d)
    query_rob_feats = {}
    query_clip_feats = {}
    for i in tqdm(range(0, len(unique_queries), 32), desc="Extracting Query Embeddings"):
        batch_q = unique_queries[i:i + 32]
        r_in = rob_tok(
            batch_q, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(DEVICE)
        r_out = rob_model(**r_in).last_hidden_state
        r_attn = r_in["attention_mask"].unsqueeze(-1).float()
        r_pool = F.normalize((r_out * r_attn).sum(dim=1) / r_attn.sum(dim=1).clamp(min=1e-6), dim=-1).cpu()

        c_in = clip_proc(
            text=batch_q, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(DEVICE)
        c_out = clip_model.get_text_features(**c_in)
        if not isinstance(c_out, torch.Tensor):
            c_out = c_out.pooler_output
        c_pool = F.normalize(c_out, dim=-1).cpu()

        for q_str, rq, cq in zip(batch_q, r_pool, c_pool):
            query_rob_feats[q_str] = rq
            query_clip_feats[q_str] = cq

    payload = {
        "doc_vis_feats": doc_vis_feats,
        "doc_vis_mask": doc_vis_mask,
        "doc_txt_feats": doc_txt_feats,
        "doc_txt_mask": doc_txt_mask,
        "query_rob_feats": query_rob_feats,
        "query_clip_feats": query_clip_feats,
    }
    torch.save(payload, EMB_CACHE_PATH)
    print(f"Saved multimodal cache to {EMB_CACHE_PATH}")
    return payload


class VisDoMRankingDataset(Dataset):
    def __init__(self, records, feats, doc_texts):
        self.records = records
        self.feats = feats
        self.doc_texts = doc_texts

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        q = r["question"]
        q_rob = self.feats["query_rob_feats"][q]
        q_clip = self.feats["query_clip_feats"][q]

        vis_list, vis_m_list, txt_list, txt_m_list = [], [], [], []
        corpus = []
        for c in r["candidates"]:
            key = f"{r['subset']}::{c}"
            vis_list.append(self.feats["doc_vis_feats"][key])
            vis_m_list.append(self.feats["doc_vis_mask"][key])
            txt_list.append(self.feats["doc_txt_feats"][key])
            txt_m_list.append(self.feats["doc_txt_mask"][key])
            toks = re.findall(r"\w+", self.doc_texts.get(key, "").lower())
            corpus.append(toks if toks else ["empty"])

        # Lexical BM25 prior signal (normalized across the 5 candidates)
        bm25 = BM25Okapi(corpus)
        bm25_scores = np.array(bm25.get_scores(re.findall(r"\w+", q.lower())), dtype=np.float32)
        if bm25_scores.std() > 1e-6:
            bm25_scores = (bm25_scores - bm25_scores.mean()) / (bm25_scores.std() + 1e-6)
        else:
            bm25_scores = np.zeros(5, dtype=np.float32)

        return {
            "q_rob": q_rob,
            "q_clip": q_clip,
            "doc_vis": torch.stack(vis_list),       # [5, 6, 512]
            "doc_vis_m": torch.stack(vis_m_list),   # [5, 6]
            "doc_txt": torch.stack(txt_list),       # [5, 4, 768]
            "doc_txt_m": torch.stack(txt_m_list),   # [5, 4]
            "bm25": torch.tensor(bm25_scores),      # [5]
            "gold_idx": torch.tensor(r["gold_idx"], dtype=torch.long),
        }


class DualStreamCrossAttentionRanker(nn.Module):
    """
    Dual-Stream Visual-Language Encoder Projection + Multi-Head Cross-Attention Fusion
    matching Section 3 of the methodology, supporting ablation modes:
      - 'full': Visual + Textual + Cross-Attention + Lexical Residual
      - 'no_cross_attn': Bi-encoder pooled cosine similarity (no cross-attention)
      - 'text_only': Textual stream + Cross-Attention only (no visual features)
      - 'visual_only': Visual stream + Cross-Attention only (no textual features)
    """
    def __init__(self, d_model=256, mode="full", dropout=0.2):
        super().__init__()
        self.mode = mode
        self.q_proj = nn.Sequential(
            nn.Linear(768 + 512, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(768, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Modality type embeddings (0 = visual page token, 1 = text chunk token)
        self.mod_emb = nn.Embedding(2, d_model)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=4, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.score_head = nn.Linear(d_model, 1)
        self.lexical_gate = nn.Parameter(torch.tensor(0.35))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1.0 / 0.07)))

    def forward(self, q_rob, q_clip, doc_vis, doc_vis_m, doc_txt, doc_txt_m, bm25):
        B, K, P, _ = doc_vis.shape
        _, _, C, _ = doc_txt.shape

        q_vec = self.q_proj(torch.cat([q_rob, q_clip], dim=-1))  # [B, D]
        q_norm = F.normalize(q_vec, dim=-1)

        v_tok = self.vis_proj(doc_vis) + self.mod_emb.weight[0]  # [B, K, P, D]
        t_tok = self.txt_proj(doc_txt) + self.mod_emb.weight[1]  # [B, K, C, D]

        if self.mode == "visual_only":
            tokens = v_tok
            valid_mask = doc_vis_m
        elif self.mode == "text_only":
            tokens = t_tok
            valid_mask = doc_txt_m
        else:
            tokens = torch.cat([v_tok, t_tok], dim=2)            # [B, K, P+C, D]
            valid_mask = torch.cat([doc_vis_m, doc_txt_m], dim=2)

        # Ensure at least 1 valid token to prevent NaN in attention
        all_false = ~valid_mask.any(dim=-1, keepdim=True)
        valid_mask = valid_mask | all_false

        if self.mode == "no_cross_attn":
            mask_f = valid_mask.unsqueeze(-1).float()
            doc_pooled = (tokens * mask_f).sum(dim=2) / mask_f.sum(dim=2).clamp(min=1.0)
            doc_norm = F.normalize(doc_pooled, dim=-1)
            cos_sim = torch.einsum("bd,bkd->bk", q_norm, doc_norm)
            logits = cos_sim * self.logit_scale.exp().clamp(max=50.0)
            return logits

        # Cross-Attention: Query attends over candidate's multimodal sequence (pages + text chunks)
        BK = B * K
        L = tokens.size(2)
        q_in = q_vec.unsqueeze(1).expand(B, K, -1).reshape(BK, 1, -1)
        kv_in = tokens.reshape(BK, L, -1)
        key_padding_mask = ~valid_mask.reshape(BK, L)

        attn_out, _ = self.cross_attn(
            query=q_in, key=kv_in, value=kv_in, key_padding_mask=key_padding_mask
        )
        z = self.norm1(q_in + attn_out)
        z = self.norm2(z + self.ffn(z)).squeeze(1)  # [BK, D]

        z_norm = F.normalize(z, dim=-1).view(B, K, -1)
        cos_sim = torch.einsum("bd,bkd->bk", q_norm, z_norm)
        mlp_score = self.score_head(z).view(B, K)

        logits = (cos_sim + 0.5 * mlp_score) * self.logit_scale.exp().clamp(max=50.0)
        if self.mode == "full":
            logits = logits + self.lexical_gate * bm25
        return logits


@torch.no_grad()
def evaluate_model(model, loader, raw_records=None):
    model.eval()
    ranks = []
    detailed_preds = []
    idx_offset = 0

    for batch in loader:
        q_rob = batch["q_rob"].to(DEVICE)
        q_clip = batch["q_clip"].to(DEVICE)
        doc_vis = batch["doc_vis"].to(DEVICE)
        doc_vis_m = batch["doc_vis_m"].to(DEVICE)
        doc_txt = batch["doc_txt"].to(DEVICE)
        doc_txt_m = batch["doc_txt_m"].to(DEVICE)
        bm25 = batch["bm25"].to(DEVICE)
        gold_idx = batch["gold_idx"].cpu().numpy()

        logits = model(q_rob, q_clip, doc_vis, doc_vis_m, doc_txt, doc_txt_m, bm25)
        probs = F.softmax(logits, dim=-1).cpu().numpy()

        for b_i in range(len(gold_idx)):
            order = np.argsort(-probs[b_i])
            g = int(gold_idx[b_i])
            rank = int(np.where(order == g)[0][0]) + 1
            ranks.append(rank)

            if raw_records is not None:
                rec = raw_records[idx_offset + b_i]
                detailed_preds.append({
                    "sample_id": rec["sample_id"],
                    "subset": rec["subset"],
                    "question": rec["question"],
                    "gold_doc": rec["gold_doc"],
                    "predicted_top1": rec["candidates"][int(order[0])],
                    "predicted_rank_list": [rec["candidates"][int(o)] for o in order],
                    "gold_rank": rank,
                    "top1_prob": round(float(probs[b_i][order[0]]), 4),
                    "gold_prob": round(float(probs[b_i][g]), 4),
                })
        idx_offset += len(gold_idx)

    return compute_metrics(ranks), ranks, detailed_preds


def train_variant(mode, train_loader, val_loader, test_loader, test_records, epochs=18, lr=3e-4):
    torch.manual_seed(SEED)
    model = DualStreamCrossAttentionRanker(d_model=D_MODEL, mode=mode, dropout=0.25).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_mrr = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                batch["q_rob"].to(DEVICE),
                batch["q_clip"].to(DEVICE),
                batch["doc_vis"].to(DEVICE),
                batch["doc_vis_m"].to(DEVICE),
                batch["doc_txt"].to(DEVICE),
                batch["doc_txt_m"].to(DEVICE),
                batch["bm25"].to(DEVICE),
            )
            # InfoNCE contrastive cross-entropy loss over the 5 candidates
            loss = F.cross_entropy(logits, batch["gold_idx"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        val_metrics, _, _ = evaluate_model(model, val_loader)
        if val_metrics["MRR"] > best_val_mrr:
            best_val_mrr = val_metrics["MRR"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_metrics, test_ranks, detailed_preds = evaluate_model(
        model, test_loader, raw_records=test_records if mode == "full" else None
    )
    if mode == "full":
        torch.save(best_state, os.path.join(CACHE_DIR, "best_visdom_ranker.pt"))
    return test_metrics, test_ranks, detailed_preds


def main():
    with open(os.path.join(CACHE_DIR, "data_splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(os.path.join(CACHE_DIR, "doc_texts.json"), "r", encoding="utf-8") as f:
        doc_texts = json.load(f)

    feats = precompute_features(splits, doc_texts)

    train_ds = VisDoMRankingDataset(splits["train"], feats, doc_texts)
    val_ds = VisDoMRankingDataset(splits["val"], feats, doc_texts)
    test_ds = VisDoMRankingDataset(splits["test"], feats, doc_texts)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    variants = [
        ("full", "Proposed Full Model (Dual-Stream + Cross-Attention)"),
        ("no_cross_attn", "Ablation 1: Without Cross-Attention (Bi-Encoder Cosine)"),
        ("text_only", "Ablation 2: Without Visual Stream (Text-Only)"),
        ("visual_only", "Ablation 3: Without Textual Stream (Visual-Only)"),
    ]

    all_results = {}
    full_preds = []

    for mode, label in variants:
        print(f"\nTraining & Evaluating: {label}...")
        metrics, ranks, preds = train_variant(
            mode, train_loader, val_loader, test_loader, splits["test"]
        )
        print(f"  -> Test Metrics: {metrics}")
        all_results[label] = metrics
        if mode == "full":
            full_preds = preds

    # Per-subset breakdown for the Proposed Full Model
    subset_breakdown = {}
    for sub in ["FetaTab", "PaperTab", "SciGraphQA", "SlideVQA", "SPIQA"]:
        sub_ranks = [p["gold_rank"] for p in full_preds if p["subset"] == sub]
        subset_breakdown[sub] = {
            "count": len(sub_ranks),
            **compute_metrics(sub_ranks),
        }

    print("\n=== PER-DOMAIN BREAKDOWN (PROPOSED FULL MODEL) ===")
    for sub, m in subset_breakdown.items():
        print(f"  {sub:12s} (n={m['count']}): {m}")

    # Save error analysis & qualitative examples
    failures = [p for p in full_preds if p["gold_rank"] > 1]
    successes = [p for p in full_preds if p["gold_rank"] == 1 and p["top1_prob"] > 0.70]

    summary_payload = {
        "model_and_ablations": all_results,
        "per_subset_breakdown": subset_breakdown,
        "total_test_samples": len(full_preds),
        "total_failures": len(failures),
    }
    with open(os.path.join(CACHE_DIR, "final_experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    with open(os.path.join(CACHE_DIR, "error_cases.json"), "w", encoding="utf-8") as f:
        json.dump(failures[:25], f, indent=2)

    with open(os.path.join(CACHE_DIR, "qualitative_wins.json"), "w", encoding="utf-8") as f:
        json.dump(successes[:25], f, indent=2)

    print("\nSaved all experiment outputs to cache/final_experiment_results.json, error_cases.json, and qualitative_wins.json!")


if __name__ == "__main__":
    main()