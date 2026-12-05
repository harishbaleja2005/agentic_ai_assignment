import os
import re
import numpy as np
from pypdf import PdfReader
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
PDF_PATH = os.path.join(BASE_DIR, "gym_policy.pdf")

BASE_FEES_INR = {
    1: 2500.0,
    3: 6500.0,
    6: 11500.0,
    12: 20000.0,
}

_INDEX_CACHE = None


def _load_and_chunk_pdf(pdf_path: str = PDF_PATH, chunk_size: int = 340, overlap: int = 60) -> list:
    """Extract text from 'gym_policy.pdf' and split into overlapping policy chunks."""
    reader = PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    # Clean whitespace while preserving logical section breaks
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
    joined = " ".join(lines)

    # Split primarily along numbered policy sections, then enforce chunk_size with overlap
    sections = re.split(r"(?=\b[1-5]\.\s+[A-Z])", joined)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(sec) <= chunk_size:
            chunks.append(sec)
        else:
            start = 0
            while start < len(sec):
                end = min(len(sec), start + chunk_size)
                chunks.append(sec[start:end].strip())
                if end == len(sec):
                    break
                start += (chunk_size - overlap)
    return chunks


class LocalPolicyVectorIndex:
    """Local dense embedding + FAISS/vector index over 'gym_policy.pdf' chunks."""

    def __init__(self, pdf_path: str = PDF_PATH):
        self.chunks = _load_and_chunk_pdf(pdf_path)
        self.use_st = False
        if HAS_ST:
            try:
                self.st_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
                self.use_st = True
            except Exception:
                self.use_st = False

        if self.use_st:
            vecs = self.st_model.encode(self.chunks, normalize_embeddings=True).astype("float32")
            self.embeddings = vecs
        else:
            # Local TF-IDF + SVD dense embeddings (L2-normalized) for offline environments
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            tfidf_mat = self.vectorizer.fit_transform(self.chunks)
            n_comp = min(32, max(2, tfidf_mat.shape[0] - 1), tfidf_mat.shape[1] - 1)
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self.svd.fit_transform(tfidf_mat).astype("float32")
            norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
            self.embeddings = dense / norms

        if HAS_FAISS:
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        else:
            self.index = None

    def embed_query(self, query: str) -> np.ndarray:
        if self.use_st:
            q_vec = self.st_model.encode([query], normalize_embeddings=True).astype("float32")
            return q_vec
        q_tfidf = self.vectorizer.transform([query])
        q_dense = self.svd.transform(q_tfidf).astype("float32")
        q_norm = np.linalg.norm(q_dense, axis=1, keepdims=True) + 1e-12
        return q_dense / q_norm

    def query(self, question: str, top_k: int = 3) -> list:
        q_vec = self.embed_query(question)
        if HAS_FAISS and self.index is not None:
            scores, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))
            ranked_indices = indices[0].tolist()
            ranked_scores = scores[0].tolist()
        else:
            sims = (self.embeddings @ q_vec.T).ravel()
            ranked_indices = np.argsort(-sims)[:min(top_k, len(self.chunks))].tolist()
            ranked_scores = [float(sims[i]) for i in ranked_indices]

        results = []
        for idx, sc in zip(ranked_indices, ranked_scores):
            results.append({
                "chunk_id": int(idx),
                "score": round(float(sc), 4),
                "text": self.chunks[idx]
            })
        return results


def _get_index() -> LocalPolicyVectorIndex:
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        _INDEX_CACHE = LocalPolicyVectorIndex(PDF_PATH)
    return _INDEX_CACHE


def search_policy(question: str) -> list:
    """
    Splits 'gym_policy.pdf' into chunks, embeds them with a local embedding model,
    and returns the top 3 matching policy chunks from the vector index.
    """
    idx = _get_index()
    return idx.query(question, top_k=3)


def fee_calculator(plan_months: int, discount_pct: float = 0.0, gst_pct: float = 18.0) -> dict:
    """
    Calculate total IronPulse Fitness Club membership fee in INR:
    base_fee -> apply discount_pct -> apply gst_pct -> rounded to 2 decimal places.
    """
    m = int(plan_months)
    if m not in BASE_FEES_INR:
        raise ValueError(f"Unsupported plan_months={plan_months}. Choose from {list(BASE_FEES_INR.keys())}.")
    base_fee = BASE_FEES_INR[m]
    discount_amt = round(base_fee * (float(discount_pct) / 100.0), 2)
    discounted_subtotal = round(base_fee - discount_amt, 2)
    gst_amt = round(discounted_subtotal * (float(gst_pct) / 100.0), 2)
    total_inr = round(discounted_subtotal + gst_amt, 2)
    return {
        "plan_months": m,
        "base_fee_inr": base_fee,
        "discount_pct": float(discount_pct),
        "discount_amount_inr": discount_amt,
        "discounted_subtotal_inr": discounted_subtotal,
        "gst_pct": float(gst_pct),
        "gst_amount_inr": gst_amt,
        "total_fee_inr": total_inr
    }


if __name__ == "__main__":
    # Verify PDF page count is 1
    reader = PdfReader(PDF_PATH)
    assert len(reader.pages) == 1, f"Expected 1 page in gym_policy.pdf, got {len(reader.pages)}"
    print(f"Verified '{PDF_PATH}' is 1 page ({len(_get_index().chunks)} indexed chunks).")

    test_questions = [
        "What are the base membership fees for 1, 3, 6, and 12 months?",
        "How many days can I freeze a 6-month membership and what is the fee?",
        "What is the cancellation and refund rule within 7 days of joining?",
        "How many guest passes do 12-month members get and what are guest ID rules?",
        "What are the gym opening hours on Sunday?"
    ]
    print("\n=== TASK 1: Testing search_policy(question) on 5 Questions ===")
    for q in test_questions:
        top3 = search_policy(q)
        print(f"Q: {q}")
        print(f"  Top-1 (score={top3[0]['score']}): {top3[0]['text'][:140]}...")

    print("\n=== TASK 2: Testing fee_calculator ===")
    print("6 months, 10% discount, 18% GST ->", fee_calculator(6, 10, 18))
