import os
from pypdf import PdfReader
from typing import List, Dict

def extract_and_chunk_pdf(file_path: str, chunk_size: int = 800, overlap: int = 150) -> List[Dict]:
    """Reads a PDF page-by-page and splits text into overlapping chunks with metadata."""
    reader = PdfReader(file_path)
    filename = os.path.basename(file_path)
    chunks = []
    chunk_id = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())

        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "id": f"{filename}_p{page_num}_c{chunk_id}",
                "text": chunk_text,
                "metadata": {
                    "source": filename,
                    "page": page_num
                }
            })
            chunk_id += 1
            start += chunk_size - overlap

    return chunks