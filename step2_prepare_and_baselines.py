import ast
import glob
import json
import os
import random
import re
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rank_bm25 import BM25Okapi
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = "cache"
IMG_CACHE_DIR = os.path.join(CACHE_DIR, "page_images")
os.makedirs(IMG_CACHE_DIR, exist_ok=True)

SUBSETS = {
    "FetaTab": ("VisDoM/feta_tab/feta_tab.csv", "VisDoM/feta_tab"),
    "PaperTab": ("VisDoM/paper_tab/paper_tab.csv", "VisDoM/paper_tab"),
    "SciGraphQA": ("VisDoM/scigraphvqa/scigraphqa.csv", "VisDoM/scigraphvqa"),
    "SlideVQA": ("VisDoM/slidevqa/slidevqa.csv", "VisDoM/slidevqa"),
    "SPIQA": ("VisDoM/spiqa/spiqa.csv", "VisDoM/spiqa"),
}

MAX_PAGES = 6  # Cap pages per doc to fit comfortably in 6GB VRAM


def index_pdfs():
    """Map (subset, filename) -> full local path on disk."""
    pdf_map = {}
    for subset, (_, folder) in SUBSETS.items():
        for root, _, files in os.walk(folder):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdf_map[(subset, f)] = os.path.join(root, f)
    print(f"Indexed {len(pdf_map)} PDF files across 5 subsets.")
    return pdf_map


def safe_filename(subset, doc_name):
    clean = re.sub(r'[<>:"/\\|?*]', "_", f"{subset}__{doc_name}")
    return clean


def build_dataset_records(pdf_map):
    records = []
    for subset, (csv_path, _) in SUBSETS.items():
        df = pd.read_csv(csv_path)
        all_subset_docs = sorted(
            {doc for (s, doc) in pdf_map.keys() if s == subset}
        )
        for idx, row in df.iterrows():
            gold_doc = str(row["doc_path"]).strip()
            if (subset, gold_doc) not in pdf_map:
                continue

            try:
                cand_list = ast.literal_eval(str(row["documents"]))
                cand_list = [str(c).strip() for c in cand_list]
            except Exception:
                cand_list = []

            # Keep valid distractors present on disk
            distractors = [
                c for c in cand_list
                if c != gold_doc and (subset, c) in pdf_map
            ]
            # Fallback if fewer than 4 distractors exist in row['documents']
            if len(distractors) < 4:
                extra = [
                    d for d in all_subset_docs
                    if d != gold_doc and d not in distractors
                ]
                rng = random.Random(f"{subset}_{row['q_id']}")
                distractors.extend(rng.sample(extra, min(4 - len(distractors), len(extra))))

            rng = random.Random(f"{subset}_{row['q_id']}")
            selected_distractors = rng.sample(distractors, min(4, len(distractors)))
            pool = [gold_doc] + selected_distractors
            rng.shuffle(pool)
            gold_idx = pool.index(gold_doc)

            records.append({
                "sample_id": f"{subset}_{row['q_id']}",
                "subset": subset,
                "question": str(row["question"]).strip(),
                "answer": str(row.get("answer", "")).strip(),
                "gold_doc": gold_doc,
                "candidates": pool,
                "gold_idx": gold_idx,
            })
    return records


def extract_and_cache_docs(records, pdf_map):
    """Extract text and render up to MAX_PAGES images per unique document."""
    text_cache_path = os.path.join(CACHE_DIR, "doc_texts.json")
    if os.path.exists(text_cache_path):
        with open(text_cache_path, "r", encoding="utf-8") as f:
            doc_texts = json.load(f)
    else:
        doc_texts = {}

    unique_docs = set()
    for r in records:
        for c in r["candidates"]:
            unique_docs.add((r["subset"], c))

    print(f"Processing {len(unique_docs)} unique candidate PDFs (text + page images)...")
    for subset, doc_name in tqdm(sorted(unique_docs)):
        key = f"{subset}::{doc_name}"
        pdf_path = pdf_map[(subset, doc_name)]
        img_prefix = os.path.join(IMG_CACHE_DIR, safe_filename(subset, doc_name))

        # Check if already cached
        first_page_img = f"{img_prefix}_p0.jpg"
        if key in doc_texts and os.path.exists(first_page_img):
            continue

        try:
            doc = fitz.open(pdf_path)
            pages_text = []
            num_pages = min(len(doc), MAX_PAGES)
            for pno in range(num_pages):
                page = doc[pno]
                pages_text.append(page.get_text("text"))
                out_img = f"{img_prefix}_p{pno}.jpg"
                if not os.path.exists(out_img):
                    pix = page.get_pixmap(dpi=130)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    img.thumbnail((512, 512))
                    img.save(out_img, "JPEG", quality=85)
            doc.close()
            doc_texts[key] = "\n".join(pages_text).strip()
        except Exception as e:
            doc_texts[key] = ""

    with open(text_cache_path, "w", encoding="utf-8") as f:
        json.dump(doc_texts, f)
    return doc_texts


def compute_metrics(ranks):
    """ranks: list of 1-based ranks assigned to the gold document."""
    ranks = np.array(ranks, dtype=np.float64)
    r1 = float(np.mean(ranks <= 1))
    r2 = float(np.mean(ranks <= 2))
    r3 = float(np.mean(ranks <= 3))
    mrr = float(np.mean(1.0 / ranks))
    # Binary relevance (1 gold doc): DCG@k = 1 / log2(rank + 1) if rank <= k else 0; IDCG = 1.0
    ndcg3 = float(np.mean(np.where(ranks <= 3, 1.0 / np.log2(ranks + 1.0), 0.0)))
    ndcg5 = float(np.mean(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0)))
    return {
        "Recall@1": round(r1 * 100, 2),
        "Recall@2": round(r2 * 100, 2),
        "Recall@3": round(r3 * 100, 2),
        "MRR": round(mrr * 100, 2),
        "nDCG@3": round(ndcg3 * 100, 2),
        "nDCG@5": round(ndcg5 * 100, 2),
    }


def evaluate_bm25(test_records, doc_texts):
    ranks = []
    for r in test_records:
        corpus = [
            re.findall(r"\w+", doc_texts.get(f"{r['subset']}::{c}", "").lower())
            for c in r["candidates"]
        ]
        # Handle empty text edge case
        corpus = [toks if len(toks) > 0 else ["empty"] for toks in corpus]
        bm25 = BM25Okapi(corpus)
        q_toks = re.findall(r"\w+", r["question"].lower())
        scores = bm25.get_scores(q_toks)
        order = np.argsort(-scores)
        rank = int(np.where(order == r["gold_idx"])[0][0]) + 1
        ranks.append(rank)
    return compute_metrics(ranks)


@torch.no_grad()
def evaluate_zeroshot_clip(test_records):
    model_name = "openai/clip-vit-base-patch32"
    print(f"Loading {model_name} on {DEVICE}...")
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(DEVICE).eval()

    # Pre-compute normalized visual embeddings for unique docs in test set
    doc_emb_cache = {}
    unique_test_docs = {
        (r["subset"], c) for r in test_records for c in r["candidates"]
    }
    for subset, doc_name in tqdm(sorted(unique_test_docs), desc="Encoding CLIP docs"):
        img_prefix = os.path.join(IMG_CACHE_DIR, safe_filename(subset, doc_name))
        page_imgs = []
        for pno in range(MAX_PAGES):
            p_path = f"{img_prefix}_p{pno}.jpg"
            if os.path.exists(p_path):
                page_imgs.append(Image.open(p_path).convert("RGB"))
        if not page_imgs:
            doc_emb_cache[(subset, doc_name)] = torch.zeros(512, device=DEVICE)
            continue

        inputs = processor(images=page_imgs, return_tensors="pt").to(DEVICE)
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
        mean_feat = feats.mean(dim=0)
        mean_feat = mean_feat / (mean_feat.norm() + 1e-8)
        doc_emb_cache[(subset, doc_name)] = mean_feat

    ranks = []
    for r in tqdm(test_records, desc="Evaluating Zero-Shot CLIP"):
        q_inputs = processor(
            text=[r["question"]], return_tensors="pt", truncation=True, max_length=77
        ).to(DEVICE)
        q_feat = model.get_text_features(**q_inputs)
        if not isinstance(q_feat, torch.Tensor):
            q_feat = q_feat.pooler_output
        q_feat = q_feat[0]
        q_feat = q_feat / (q_feat.norm() + 1e-8)

        cand_embs = torch.stack([doc_emb_cache[(r["subset"], c)] for c in r["candidates"]])
        scores = torch.matmul(cand_embs, q_feat).cpu().numpy()
        order = np.argsort(-scores)
        rank = int(np.where(order == r["gold_idx"])[0][0]) + 1
        ranks.append(rank)

    return compute_metrics(ranks)


def main():
    pdf_map = index_pdfs()
    records = build_dataset_records(pdf_map)
    print(f"Total valid samples built: {len(records)}")

    # Stratified 70 / 15 / 15 split
    subsets = [r["subset"] for r in records]
    train_rec, temp_rec = train_test_split(
        records, test_size=0.30, random_state=SEED, stratify=subsets
    )
    temp_subsets = [r["subset"] for r in temp_rec]
    val_rec, test_rec = train_test_split(
        temp_rec, test_size=0.50, random_state=SEED, stratify=temp_subsets
    )

    splits = {"train": train_rec, "val": val_rec, "test": test_rec}
    with open(os.path.join(CACHE_DIR, "data_splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"Splits saved -> Train: {len(train_rec)}, Val: {len(val_rec)}, Test: {len(test_rec)}")

    doc_texts = extract_and_cache_docs(records, pdf_map)

    print("\nRunning Baseline 1: BM25 (Sparse Lexical)...")
    bm25_res = evaluate_bm25(test_rec, doc_texts)
    print("BM25 Test Metrics:", bm25_res)

    print("\nRunning Baseline 2: Zero-Shot CLIP (Dense Visual)...")
    clip_res = evaluate_zeroshot_clip(test_rec)
    print("Zero-Shot CLIP Test Metrics:", clip_res)

    results = {"BM25": bm25_res, "Zero-Shot CLIP": clip_res}
    with open(os.path.join(CACHE_DIR, "baseline_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()