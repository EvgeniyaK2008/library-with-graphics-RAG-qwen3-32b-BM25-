import re
import os
import sys
import pickle
import numpy as np
import fitz
import pytesseract
import faiss
import ollama

from PIL import Image, ImageEnhance, ImageFilter
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from tqdm import tqdm

MODEL = "qwen3:32b"
EMBED_MODEL = "intfloat/multilingual-e5-large"
CHUNK_SIZE = 800
OVERLAP = 80
OCR_DPI = 300
INDEX_FILE = "index.pkl"

# Optional: set paths if not in system PATH
# pytesseract.pytesseract.tesseract_cmd = r"C:\path\to\tesseract.exe"

embedder = SentenceTransformer(EMBED_MODEL)
chunks_list: list = []
faiss_index = None
bm25_index = None


def check_ollama() -> bool:
    try:
        result = ollama.list()
        models = result.models if hasattr(result, "models") else result.get("models", [])
        names = [(m.model if hasattr(m, "model") else m.get("name", "?")) for m in models]
        if not any(MODEL in n for n in names):
            print(f"Model {MODEL!r} not found. Run: ollama pull {MODEL}")
        return True
    except Exception as e:
        print(f"Ollama unavailable: {e}\nMake sure to run: ollama serve")
        return False


def _ocr(img: Image.Image) -> str:
    img = img.convert("L").filter(ImageFilter.SHARPEN)
    img = ImageEnhance.Contrast(img).enhance(2.0)
    return pytesseract.image_to_string(
        img, lang="rus+eng",
        config="--oem 3 --psm 6 -c preserve_interword_spaces=1"
    )


def clean_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    for bad, good in [("¢","ц"),("©","с"),("®","о"),("€","е"),("´","ь"),("¸","ё")]:
        text = text.replace(bad, good)
    lines = [l for l in text.split("\n")
             if len(l.strip()) > 2 and not re.fullmatch(r"[\W\d\s]{1,5}", l.strip())]
    return "\n".join(lines).strip()


def extract_pdf(pdf_path: str) -> str:
    cache_dir = "pdf_cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, os.path.basename(pdf_path) + ".txt")

    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            return f.read()

    doc = fitz.open(pdf_path)
    text_pages, scan_pages = {}, []

    for i, page in enumerate(doc):
        raw = page.get_text("text")
        if sum(c.isalpha() for c in raw) >= 80:
            text_pages[i] = clean_text(raw)
        else:
            scan_pages.append(i)
    doc.close()

    print(f"Pages: {len(text_pages)} text | {len(scan_pages)} OCR")

    ocr_results = {}
    if scan_pages:
        doc = fitz.open(pdf_path)
        for i in tqdm(scan_pages, desc="OCR"):
            pix = doc[i].get_pixmap(dpi=OCR_DPI)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            ocr_results[i] = clean_text(_ocr(img))
        doc.close()

    full = "\n\n".join(
        text_pages.get(i, ocr_results.get(i, "")) for i in range(len(text_pages) + len(scan_pages))
    )
    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(full)
    return full


def split_text(text: str) -> list:
    result, start = [], 0
    while start < len(text):
        chunk = text[start: start + CHUNK_SIZE].strip()
        if len(chunk) > 10:
            result.append(chunk)
        start += CHUNK_SIZE - OVERLAP
    return result


def build_index(text_chunks: list):
    global faiss_index, bm25_index
    if not text_chunks:
        print("No chunks to index.")
        return

    all_emb = []
    for i in tqdm(range(0, len(text_chunks), 32), desc="Embedding"):
        batch = text_chunks[i: i + 32]
        all_emb.append(embedder.encode(batch, normalize_embeddings=True))
    embs = np.vstack(all_emb).astype("float32")

    faiss_index = faiss.IndexFlatIP(embs.shape[1])
    faiss_index.add(embs)
    bm25_index = BM25Okapi([c.lower().split() for c in text_chunks])
    print(f"Index built: {faiss_index.ntotal} vectors")


def search(query: str, k: int = 5) -> list:
    if faiss_index is None or not chunks_list:
        return []

    scores: dict = {}
    q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")

    _, ids = faiss_index.search(q_emb, k * 2)
    for rank, idx in enumerate(ids[0]):
        if idx >= 0:
            scores[int(idx)] = scores.get(int(idx), 0) + 0.6 / (rank + 1)

    bm_scores = bm25_index.get_scores(query.lower().split())
    for rank, idx in enumerate(np.argsort(bm_scores)[::-1][: k * 2]):
        scores[int(idx)] = scores.get(int(idx), 0) + 0.4 / (rank + 1)

    top = sorted(scores, key=lambda i: scores[i], reverse=True)[:k]
    return [chunks_list[i] for i in top]


def save_index():
    with open(INDEX_FILE, "wb") as f:
        pickle.dump({"faiss": faiss.serialize_index(faiss_index), "chunks": chunks_list}, f)


def load_index() -> bool:
    global faiss_index, bm25_index, chunks_list
    if not os.path.exists(INDEX_FILE):
        return False
    with open(INDEX_FILE, "rb") as f:
        data = pickle.load(f)
    faiss_index = faiss.deserialize_index(data["faiss"])
    chunks_list = data["chunks"]
    bm25_index = BM25Okapi([c.lower().split() for c in chunks_list])
    print(f"Index loaded: {len(chunks_list)} chunks")
    return True


def ask(query: str, k: int = 4):
    if faiss_index is None:
        print("Load a PDF first.")
        return

    ctx = search(query, k=k)
    if not ctx:
        print("No relevant context found.")
        return

    context = "\n\n---\n\n".join(ctx)
    prompt = (
        "You are a helpful assistant. Answer strictly based on the provided context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\nAnswer:"
    )

    try:
        stream = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 600, "num_ctx": 4096},
            stream=True,
        )
        for chunk in stream:
            token = (
                chunk.message.content if hasattr(chunk, "message")
                else chunk["message"]["content"]
            )
            print(token, end="", flush=True)
    except Exception as e:
        print(f"\nOllama error: {e}")
        return

    print("\n\nSources:")
    for i, c in enumerate(ctx[:2], 1):
        print(f"  [{i}] {c[:200].replace(chr(10), ' ')}…")
    print()


if __name__ == "__main__":
    check_ollama()

    if not load_index():
        pdf_path = sys.argv[1] if len(sys.argv) > 1 else input("PDF path: ").strip()

        if not os.path.exists(pdf_path):
            print(f"File not found: {pdf_path}")
            sys.exit(1)

        text = extract_pdf(pdf_path)
        if len(text) < 100:
            print("Extracted text too short — possibly a bad scan.")
            sys.exit(1)

        chunks_list.extend(split_text(text))
        build_index(chunks_list)
        save_index()

    print("Ask questions. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            break
        ask(q)
