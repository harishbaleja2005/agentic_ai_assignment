# Retrieval-Augmented Generation (RAG)
RAG grounds language model responses in external documents retrieved at query time.
Documents are split into overlapping chunks and encoded into dense vector embeddings.
Cosine similarity or inner product search retrieves the top-k most relevant passages.
Combining lexical BM25 with vector search improves recall on exact technical terms.
