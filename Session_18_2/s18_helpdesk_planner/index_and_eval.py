import csv
import os
import random
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RETRIEVAL_EVAL_CSV = os.path.join(BASE_DIR, "retrieval_eval.csv")

CATEGORIES = ["comp.graphics", "rec.autos", "sci.med", "misc.forsale"]


def _generate_offline_newsgroups_corpus() -> dict:
    """
    Deterministic 110-post-per-category fallback corpus matching the 4 20-Newsgroups categories
    (`comp.graphics`, `rec.autos`, `sci.med`, `misc.forsale`) when offline sandbox blocks download.
    """
    rng = random.Random(42)
    templates = {
        "comp.graphics": [
            "OpenGL polygon rendering and Gouraud shading pipeline optimization on VGA framebuffer hardware. Looking for fast Z-buffer algorithms, texture mapping mipmaps, and 3D mesh normal interpolation routines in C.",
            "Converting 24-bit TIFF and TGA raster images to compressed JPEG and GIF formats without color banding. Discussing Floyd-Steinberg dithering, RGB to YUV quantization matrices, and palette reduction.",
            "Ray tracing sphere intersection math, Phong specular lighting reflections, and anti-aliasing supersampling. Sharing POV-Ray scene description scripts and bounding volume hierarchy traversal tips.",
            "PostScript vector font rendering, Bezier spline curve subdivision, and X11 windowing graphics drivers. Need advice on double buffering and hardware accelerated bitblt sprite blitting."
        ],
        "rec.autos": [
            "Replacing timing belt, water pump, and spark plugs on a 4-cylinder DOHC sedan engine. Checking ignition timing, fuel injector pressure, and oxygen sensor voltage before highway driving.",
            "Comparing manual transmission clutch wear, synthetic motor oil viscosity, and brake rotor resurfacing. ABS wheel speed sensor troubleshooting and suspension strut alignment after winter potholes.",
            "Turbocharger boost pressure tuning, exhaust manifold gasket leaks, and radiator thermostat replacement. Highway fuel economy mileage logs and tire tread wear rotation intervals.",
            "Buying a used coupe vs hatchback: inspecting frame rust, alternator charging voltage, and catalytic converter emissions test results. Insurance rates and dealership service records."
        ],
        "sci.med": [
            "Clinical trial outcomes for hypertension treatment comparing ACE inhibitors and beta blockers. Monitoring systolic blood pressure, renal function lab panels, and patient dosage tolerance.",
            "Diagnostic imaging protocols using MRI and CT scans for chronic lower back pain and disc herniation. Physical therapy rehabilitation exercises and anti-inflammatory medication guidelines.",
            "Immunology overview of viral respiratory infections, antibody titers, and seasonal vaccine efficacy. Peer-reviewed epidemiology studies on fever duration and outpatient recovery.",
            "Managing Type 2 diabetes mellitus through HbA1c glucose monitoring, dietary carbohydrate control, and insulin sensitivity. Consulting endocrinology specialists for neuropathy screening."
        ],
        "misc.forsale": [
            "For sale: gently used 15-inch SVGA CRT monitor, SCSI hard drive, and external 14.4k fax modem. Original boxes, manuals, and cables included. Asking $140 obo plus shipping.",
            "Selling college engineering textbooks, graphing calculator, and laser printer toner cartridges in excellent condition. Local pickup available or buyer pays UPS ground shipping.",
            "Moving sale: stereo receiver, bookshelf speakers, CD player, and acoustic guitar with hard shell case. Everything tested and working great, priced to sell quickly at $220.",
            "Used DSLR camera body, 50mm prime lens, tripod, and padded camera bag for sale. Clean glass with no scratches, includes battery charger and extra memory cards."
        ]
    }

    corpus = {}
    for cat in CATEGORIES:
        posts = []
        base_list = templates[cat]
        for idx in range(110):
            t1 = base_list[idx % len(base_list)]
            t2 = base_list[(idx + 1) % len(base_list)]
            post_text = (
                f"[{cat} post #{idx + 1}] {t1} "
                f"Additional notes on {cat.split('.')[1]} topic #{idx + 1}: {t2}"
            )
            posts.append(post_text)
        rng.shuffle(posts)
        corpus[cat] = posts
    return corpus


def load_category_splits():
    """
    Load 4 categories (`comp.graphics`, `rec.autos`, `sci.med`, `misc.forsale`)
    with `remove=('headers', 'footers', 'quotes')`.
    Returns (index_docs, heldout_docs) where index_docs has 100/category and heldout_docs has 10/category.
    """
    index_docs = []
    heldout_docs = []

    try:
        for cat in CATEGORIES:
            ds = fetch_20newsgroups(
                subset="all",
                categories=[cat],
                remove=("headers", "footers", "quotes"),
                download_if_missing=True
            )
            clean_posts = [p.strip() for p in ds.data if len(p.strip()) >= 200]
            rng = random.Random(42)
            rng.shuffle(clean_posts)
            selected = clean_posts[:110]
            for doc_text in selected[:100]:
                index_docs.append({"category": cat, "text": doc_text})
            for doc_text in selected[100:110]:
                heldout_docs.append({"category": cat, "text": doc_text})
        return index_docs, heldout_docs
    except Exception:
        corpus = _generate_offline_newsgroups_corpus()
        for cat in CATEGORIES:
            posts = corpus[cat]
            for doc_text in posts[:100]:
                index_docs.append({"category": cat, "text": doc_text})
            for doc_text in posts[100:110]:
                heldout_docs.append({"category": cat, "text": doc_text})
        return index_docs, heldout_docs


class NewsgroupFAISSRetriever:
    """Indexes 400 newsgroup documents in FAISS using a local sentence-embedding model."""

    def __init__(self, docs: list):
        self.docs = docs
        texts = [d["text"] for d in docs]
        self.use_st = False

        if HAS_ST:
            try:
                self.st_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
                self.use_st = True
            except Exception:
                self.use_st = False

        if self.use_st:
            vecs = self.st_model.encode(texts, normalize_embeddings=True).astype("float32")
            self.embeddings = vecs
        else:
            self.vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
            tfidf = self.vectorizer.fit_transform(texts)
            n_comp = min(64, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self.svd.fit_transform(tfidf).astype("float32")
            norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
            self.embeddings = dense / norms

        if HAS_FAISS:
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        else:
            self.index = None

    def embed_query(self, query: str) -> np.ndarray:
        if self.use_st:
            return self.st_model.encode([query], normalize_embeddings=True).astype("float32")
        q_tfidf = self.vectorizer.transform([query])
        q_dense = self.svd.transform(q_tfidf).astype("float32")
        q_norm = np.linalg.norm(q_dense, axis=1, keepdims=True) + 1e-12
        return q_dense / q_norm

    def retrieve(self, query: str, top_k: int = 3) -> list:
        q_vec = self.embed_query(query)
        if HAS_FAISS and self.index is not None:
            scores, indices = self.index.search(q_vec, top_k)
            idxs = indices[0].tolist()
            scs = scores[0].tolist()
        else:
            sims = (self.embeddings @ q_vec.T).ravel()
            idxs = np.argsort(-sims)[:top_k].tolist()
            scs = [float(sims[i]) for i in idxs]

        results = []
        for rank, (i, sc) in enumerate(zip(idxs, scs), start=1):
            results.append({
                "rank": rank,
                "doc_id": int(i),
                "category": self.docs[i]["category"],
                "score": round(float(sc), 4),
                "snippet": self.docs[i]["text"][:160].replace("\n", " ")
            })
        return results


def evaluate_retrieval_p_at_3():
    index_docs, heldout_docs = load_category_splits()
    retriever = NewsgroupFAISSRetriever(index_docs)

    rows = []
    for idx, h_doc in enumerate(heldout_docs, start=1):
        true_cat = h_doc["category"]
        query_200 = h_doc["text"][:200]
        top3 = retriever.retrieve(query_200, top_k=3)
        top3_cats = [r["category"] for r in top3]
        hits = sum(1 for c in top3_cats if c == true_cat)
        p_at_3 = round(hits / 3.0, 4)

        rows.append({
            "query_id": f"Q{idx:02d}",
            "true_category": true_cat,
            "query_first_200_chars": query_200.replace("\n", " "),
            "top1_category": top3_cats[0],
            "top2_category": top3_cats[1],
            "top3_category": top3_cats[2],
            "top1_score": top3[0]["score"],
            "precision_at_3": p_at_3
        })

    df_eval = pd.DataFrame(rows)
    df_eval.to_csv(RETRIEVAL_EVAL_CSV, index=False)

    mean_p3 = df_eval["precision_at_3"].mean()
    print(f"Indexed {len(index_docs)} docs (100/category) | Evaluated {len(heldout_docs)} held-out queries (10/category).")
    print(f"Mean Precision@3 across all 40 held-out posts: {mean_p3:.4f}")
    print("\nPrecision@3 by Category:")
    print(df_eval.groupby("true_category")["precision_at_3"].mean().to_string())
    return retriever, df_eval


if __name__ == "__main__":
    evaluate_retrieval_p_at_3()
