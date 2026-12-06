"""Hand-built tokeniser, vocabulary (fit on TRAIN only), counts, and TF-IDF using scipy.sparse."""

import math
import re
from collections import Counter
import numpy as np
from scipy import sparse

TOKEN_RE = re.compile(r"[a-z]+|\d+")

# Compact English stop-word list that preserves legally meaningful words
# (e.g., no, not, without, any, shall, may, unless, prior, upon, under, days).
STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "for", "from", "had", "has", "have", "he", "her", "him", "his", "i",
        "in", "into", "is", "it", "its", "of", "on", "or", "our", "she", "so",
        "such", "that", "the", "their", "them", "there", "these", "they", "this",
        "those", "to", "was", "we", "were", "which", "who", "with", "would",
        "you", "your",
    }
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenisation without external NLP libraries."""
    tokens = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return [t for t in tokens if len(t) > 1]


def extract_ngrams(
    tokens: list[str],
    ngram_range: tuple[int, int] = (1, 2),
) -> list[str]:
    """Build unigrams and/or bigrams from a token list."""
    min_n, max_n = ngram_range
    grams: list[str] = []
    if min_n <= 1 <= max_n:
        grams.extend(tokens)
    if min_n <= 2 <= max_n and len(tokens) >= 2:
        grams.extend(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))
    return grams


class TextVectorizer:
    """Hand-built count and TF-IDF vectoriser fitted strictly on training text."""

    def __init__(
        self,
        min_df: int = 3,
        max_df_ratio: float = 0.95,
        max_features: int = 15000,
        ngram_range: tuple[int, int] = (1, 2),
        remove_stopwords: bool = True,
        sublinear_tf: bool = True,
    ) -> None:
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.remove_stopwords = remove_stopwords
        self.sublinear_tf = sublinear_tf
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.array([], dtype=np.float64)
        self.feature_names_: list[str] = []

    def _doc_terms(self, text: str) -> list[str]:
        tokens = tokenize(text, remove_stopwords=self.remove_stopwords)
        return extract_ngrams(tokens, ngram_range=self.ngram_range)

    def fit(self, texts: list[str]) -> "TextVectorizer":
        """Fit vocabulary and smooth IDF weights on training documents only."""
        n_docs = len(texts)
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(self._doc_terms(text)))

        max_df = int(self.max_df_ratio * n_docs)
        candidates = [
            (term, df)
            for term, df in doc_freq.items()
            if df >= self.min_df and df <= max_df
        ]
        # Keep the most frequent terms up to max_features, then sort alphabetically for stability
        candidates.sort(key=lambda item: (-item[1], item[0]))
        if self.max_features is not None:
            candidates = candidates[: self.max_features]
        candidates.sort(key=lambda item: item[0])

        self.feature_names_ = [term for term, _ in candidates]
        self.vocab_ = {term: idx for idx, term in enumerate(self.feature_names_)}
        self.idf_ = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in candidates],
            dtype=np.float64,
        )
        return self

    def transform_counts(self, texts: list[str]) -> sparse.csr_matrix:
        """Transform texts into a sparse raw term-count matrix."""
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        vocab = self.vocab_

        for row_idx, text in enumerate(texts):
            counts = Counter(t for t in self._doc_terms(text) if t in vocab)
            for term, cnt in counts.items():
                rows.append(row_idx)
                cols.append(vocab[term])
                vals.append(float(cnt))

        return sparse.csr_matrix(
            (vals, (rows, cols)),
            shape=(len(texts), len(vocab)),
            dtype=np.float32,
        )

    def transform_tfidf(self, texts: list[str]) -> sparse.csr_matrix:
        """Transform texts into an L2-normalized sparse TF-IDF matrix."""
        mat = self.transform_counts(texts).astype(np.float64)
        if self.sublinear_tf and mat.nnz > 0:
            mat.data = 1.0 + np.log(mat.data)
        # Multiply each column by its training IDF
        mat = mat.multiply(self.idf_).tocsr()
        # L2-normalize each row so long clauses do not dominate feature scale
        row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
        row_norms[row_norms == 0.0] = 1.0
        inv_norms = sparse.diags(1.0 / row_norms)
        return (inv_norms @ mat).astype(np.float32).tocsr()

    def to_dict(self) -> dict:
        return {
            "min_df": self.min_df,
            "max_df_ratio": self.max_df_ratio,
            "max_features": self.max_features,
            "ngram_range": list(self.ngram_range),
            "remove_stopwords": self.remove_stopwords,
            "sublinear_tf": self.sublinear_tf,
            "feature_names": self.feature_names_,
            "idf": self.idf_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TextVectorizer":
        vec = cls(
            min_df=data["min_df"],
            max_df_ratio=data["max_df_ratio"],
            max_features=data["max_features"],
            ngram_range=tuple(data["ngram_range"]),
            remove_stopwords=data["remove_stopwords"],
            sublinear_tf=data["sublinear_tf"],
        )
        vec.feature_names_ = list(data["feature_names"])
        vec.vocab_ = {term: idx for idx, term in enumerate(vec.feature_names_)}
        vec.idf_ = np.array(data["idf"], dtype=np.float64)
        return vec
