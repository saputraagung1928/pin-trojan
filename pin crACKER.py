#!/usr/bin/env python3
"""
Mini Search Engine (Inverted Index + BM25 Ranking)
Mendukung pengindeksan folder lokal dan pencarian interaktif.
"""

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

STOPWORDS = {
    "dan", "yang", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
    "pada", "adalah", "atau", "the", "a", "an", "is", "are", "of", "in", "to",
}
TEXT_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".py", ".html"}


def tokenize(text: str) -> list[str]:
    """Memecah teks menjadi token huruf kecil tanpa stopwords."""
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


class BM25SearchEngine:
    """Mesin pencari berbasis Inverted Index dan skor relevansi BM25."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: dict[str, dict[str, str]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.inverted_index: dict[str, dict[str, int]] = defaultdict(dict)
        self.avg_doc_len: float = 0.0

    def add_document(self, doc_id: str, title: str, content: str) -> None:
        """Menambahkan dokumen ke dalam indeks."""
        tokens = tokenize(f"{title} {content}")
        self.docs[doc_id] = {"title": title, "content": content}
        self.doc_lengths[doc_id] = len(tokens)

        counts = Counter(tokens)
        for term, freq in counts.items():
            self.inverted_index[term][doc_id] = freq

        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / len(self.docs) if self.docs else 0.0

    def index_directory(self, folder: Path) -> int:
        """Mengindeks seluruh file teks di dalam folder secara rekursif."""
        count = 0
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
                try:
                    content = path.read_text(encoding="utf-8", errors="ignore")
                    self.add_document(str(path), path.name, content)
                    count += 1
                except OSError:
                    continue
        return count

    def _idf(self, term: str) -> float:
        n_docs = len(self.docs)
        df = len(self.inverted_index.get(term, {}))
        return math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, object]]:
        """Mencari dokumen paling relevan berdasarkan query."""
        query_terms = tokenize(query)
        if not query_terms or not self.docs:
            return []

        scores: dict[str, float] = defaultdict(float)
        for term in query_terms:
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, tf in postings.items():
                dl = self.doc_lengths[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_doc_len))
                scores[doc_id] += idf * ((tf * (self.k1 + 1)) / denom)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for doc_id, score in ranked:
            doc = self.docs[doc_id]
            snippet = doc["content"].replace("\n", " ")[:140].strip()
            results.append({
                "id": doc_id,
                "title": doc["title"],
                "score": round(score, 4),
                "snippet": snippet,
            })
        return results


def load_sample_data(engine: BM25SearchEngine) -> None:
    """Memuat data contoh jika tidak ada folder target yang diberikan."""
    samples = [
        ("doc-1", "Algoritma Rekomendasi Video Pendek", "Sistem rekomendasi menggunakan sinyal watch time, like, share, dan pencarian kata kunci."),
        ("doc-2", "Pengantar Mesin Pencari BM25", "BM25 adalah algoritma pemeringkatan teks berbasis probabilistik dan inverted index."),
        ("doc-3", "Keamanan API & Autentikasi", "Gunakan OAuth2, rate limiting, dan validasi input untuk mengamankan endpoint pencarian."),
        ("doc-4", "Optimasi Pencarian Tagar", "Pencarian tagar dan tren membutuhkan indeks cepat serta pembersihan stopword."),
    ]
    for doc_id, title, content in samples:
        engine.add_document(doc_id, title, content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Search Engine (BM25)")
    parser.add_argument("-d", "--dir", type=Path, help="Folder dokumen lokal yang ingin diindeks")
    parser.add_argument("-q", "--query", help="Kata kunci pencarian langsung")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="Jumlah hasil maksimal (default: 5)")
    args = parser.parse_args()

    engine = BM25SearchEngine()
    if args.dir:
        if not args.dir.is_dir():
            parser.error(f"Folder tidak ditemukan: {args.dir}")
        total = engine.index_directory(args.dir)
        print(f"[+] Berhasil mengindeks {total} file dari {args.dir}")
    else:
        load_sample_data(engine)
        print(f"[+] Memuat {len(engine.docs)} dokumen contoh.")

    if args.query:
        hits = engine.search(args.query, top_k=args.top_k)
        for idx, hit in enumerate(hits, start=1):
            print(f"{idx}. [{hit['score']}] {hit['title']} ({hit['id']})\n   {hit['snippet']}...")
        return

    print("Ketik kata kunci pencarian (atau 'exit' untuk keluar):")
    while True:
        q = input("\nCari > ").strip()
        if q.lower() in {"exit", "quit", "keluar"}:
            break
        hits = engine.search(q, top_k=args.top_k)
        if not hits:
            print("Tidak ada hasil yang cocok.")
            continue
        for idx, hit in enumerate(hits, start=1):
            print(f"{idx}. [{hit['score']}] {hit['title']} ({hit['id']})\n   {hit['snippet']}...")


if __name__ == "__main__":
    main()
