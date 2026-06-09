import re
import os
import sys
import pickle
from pathlib import Path
import numpy as np
import fitz
import faiss
import easyocr
from PIL import Image, ImageEnhance, ImageFilter
from pdf2image import convert_from_path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from tqdm import tqdm
import ollama

MODEL = "qwen2.5:72b"
EMBED_MODEL = "intfloat/multilingual-e5-large"
CHUNK_SIZE = 800
OVERLAP = 80
OCR_DPI = 300
INDEX_FILE = "index.pkl"

# Keep your specific Poppler path
POPPLER_PATH = r'C:\Users\mukashova.as2958.OKEIT\Desktop\Release-26.02.0-0\poppler-26.02.0\Library\bin'

print("[INFO] Initializing EasyOCR Engine...")
ocr_reader = easyocr.Reader(['ru', 'en'], gpu=True)


def _preprocess(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w < 1500:
        scale = 1500 / w
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img = img.convert("L").filter(ImageFilter.SHARPEN)
    img = ImageEnhance.Contrast(img).enhance(1.8)
    return img.convert("RGB")


def _ocr(img: Image.Image) -> str:
    img_array = np.array(_preprocess(img))
    results = ocr_reader.readtext(img_array)
    lines = [text for (_, text, score) in results if score >= 0.5]
    return "\n".join(lines)


def clean_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    for bad, good in [("¢","ц"),("©","с"),("®","о"),("€","е"),("´","ь"),("¸","ё")]:
        text = text.replace(bad, good)
    
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if len(s) <= 2:
            continue
        if re.fullmatch(r"[\W\d\s]{1,5}", s):
            continue
        if sum(c.isalpha() for c in s) / max(len(s), 1) < 0.4:
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def is_clean_chunk(text: str, min_ratio: float = 0.5) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 30:
        return False
    cyrillic = sum('\u0400' <= c <= '\u04ff' for c in letters)
    return cyrillic / len(letters) >= min_ratio


def extract_pdf(pdf_path: str) -> str:
    cache_dir = "pdf_cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, os.path.basename(pdf_path) + ".txt")

    if os.path.exists(cache_file):
        print(f"[CACHE] Loading text from cache: {cache_file}")
        with open(cache_file, encoding="utf-8") as f:
            return f.read()

    doc = fitz.open(pdf_path)
    n = len(doc)
    print(f"[PARSING] Total pages to process: {n}")

    text_pages, scan_pages = {}, []
    for i, page in enumerate(doc):
        raw = page.get_text("text")
        letters = sum(c.isalpha() for c in raw)
        if letters >= 80:
            text_pages[i] = clean_text(raw)
        else:
            scan_pages.append(i)
    doc.close()

    print(f"[STATUS] Native text layer: {len(text_pages)} pages | Scanned layer (OCR required): {len(scan_pages)} pages")

    ocr_results = {}
    if scan_pages:
        kwargs = {"dpi": OCR_DPI}
        if POPPLER_PATH:
            kwargs["poppler_path"] = POPPLER_PATH
        all_images = convert_from_path(pdf_path, **kwargs)
        for i in tqdm(scan_pages, desc="Running GPU-OCR"):
            ocr_results[i] = clean_text(_ocr(all_images[i]))

    full = "\n\n".join(
        text_pages.get(i, ocr_results.get(i, "")) for i in range(n)
    )

    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(full)

    return full


print(f"[INFO] Loading Embedding Model: {EMBED_MODEL}")
embedder = SentenceTransformer(EMBED_MODEL)
conversation_history: list = []
chunks_list: list = []
faiss_index = None
bm25_index = None


def split_text(text: str) -> list:
    result, start = [], 0
    while start < len(text):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if len(chunk) > 40 and is_clean_chunk(chunk):
            result.append(chunk)
        start += CHUNK_SIZE - OVERLAP
    return result


def build_index(text_chunks: list):
    global faiss_index, bm25_index
    print(f"[INDEXING] Generating dense vectors for {len(text_chunks)} validated chunks...")
    all_emb = []
    for i in tqdm(range(0, len(text_chunks), 32), desc="Processing Batches"):
        batch = text_chunks[i : i + 32]
        all_emb.append(embedder.encode(batch, normalize_embeddings=True))
    embs = np.vstack(all_emb).astype("float32")

    faiss_index = faiss.IndexFlatIP(embs.shape[1])
    faiss_index.add(embs)

    bm25_index = BM25Okapi([c.lower().split() for c in text_chunks])
    print(f"[SUCCESS] Hybrid Index built: {faiss_index.ntotal} dense vectors + BM25 Lexical Index.")


def save_index():
    with open(INDEX_FILE, "wb") as f:
        pickle.dump({
            "faiss": faiss.serialize_index(faiss_index),
            "chunks": chunks_list,
        }, f)
    print(f"[SUCCESS] Saved search index database to local file: {INDEX_FILE}")


def load_index() -> bool:
    global faiss_index, bm25_index, chunks_list
    if not os.path.exists(INDEX_FILE):
        return False
    with open(INDEX_FILE, "rb") as f:
        data = pickle.load(f)
    faiss_index = data["faiss"] if isinstance(data["faiss"], faiss.Index) else faiss.deserialize_index(data["faiss"])
    chunks_list = data["chunks"]
    bm25_index = BM25Okapi([c.lower().split() for c in chunks_list])
    print(f"[SUCCESS] Loaded pre-built knowledge index containing {len(chunks_list)} text chunks.")
    return True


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


def check_ollama():
    try:
        result = ollama.list()
        models = result.models if hasattr(result, "models") else result.get("models", [])
        names = [(m.model if hasattr(m, "model") else m.get("name", "?")) for m in models]
        print(f"[OLLAMA] Active Local Models: {names}")
        if not any(MODEL in n for n in names):
            print(f"[WARNING] Requested Target Model {MODEL!r} not found. Execute: ollama pull {MODEL}")
        return True
    except Exception as e:
        print(f"[CRITICAL] Ollama service runtime is unavailable: {e}\nPlease verify: ollama serve")
        return False


def ask(query: str, k: int = 4):
    global conversation_history
    if faiss_index is None:
        print("[ERROR] Database index empty. Please ingest and scan a PDF directory first.")
        return

    # 1. Search for new relevant context for the CURRENT query
    ctx = search(query, k=k)
    context = "\n\n---\n\n".join(ctx) if ctx else "No context found."
    
    # 2. Inject the dynamic context into the user's query
    # We embed system instructions and context directly into the current turn
    enriched_prompt = (
        "Use the following retrieved document context to help answer the user's question at the end.\n"
        f"--- START RETRIEVED CONTEXT ---\n{context}\n--- END RETRIEVED CONTEXT ---\n\n"
        f"User Question: {query}"
    )

    # 3. If it's the very first message, inject the core System Mandates
    if not conversation_history:
        conversation_history.append({
            "role": "system",
            "content": (
                "You are an elite, highly precise Research Assistant and Knowledge Extraction Engine.\n"
                "Your objective is to provide professional, analytically rigorous responses based STRICTLY on the provided Context and your previous conversation history.\n"
                "CRITICAL OPERATIONAL MANDATES:\n"
                "1. GROUNDING: Do not assume, extrapolate, or infer outside the direct boundaries of the provided text.\n"
                "2. INTEGRITY: If the context and history do not contain the answer, state clearly: 'I cannot provide an answer based on the provided data source.'\n"
                "3. LANGUAGE: Generate your final output response strictly in the RUSSIAN language."
            )
        })

    # 4. Append the current enriched query to the running history
    conversation_history.append({"role": "user", "content": enriched_prompt})

    print(f"\n[QUERY] {query}")
    full_response = ""
    
    try:
        # 5. Pass the ENTIRE history to Ollama
        stream = ollama.chat(
            model=MODEL,
            messages=conversation_history,
            options={"temperature": 0.1, "num_predict": 700, "num_ctx": 16384}, # Expanded context window for history
            stream=True,
        )
        for chunk in stream:
            token = chunk.message.content if hasattr(chunk, "message") else chunk["message"]["content"]
            print(token, end="", flush=True)
            full_response += token
            
    except Exception as e:
        print(f"\n[ERROR] Inference failure during Ollama generation loop: {e}")
        # Remove the failed prompt so it doesn't break history
        conversation_history.pop()
        return

    # 6. CRITICAL: Append the model's response to the history so it remembers what it said!
    conversation_history.append({"role": "assistant", "content": full_response})

    print("\n\n[SOURCES / REFERENCED DATA CHUNKS]:")
    for i, c in enumerate(ctx[:2], 1):
        print(f"  [{i}] {c[:180].replace(chr(10), ' ')}...")
    print()
