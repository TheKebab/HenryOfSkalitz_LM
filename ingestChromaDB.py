import glob
import os

import chromadb

client = chromadb.PersistentClient(path="./chromadb-data-henry")
collection = client.get_or_create_collection(name="character")


def chunk(text):
    """One chunk per paragraph (paragraphs are separated by blank lines)."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


docs, ids = [], []
for path in sorted(glob.glob("henry_lore/*.txt")):
    with open(path, encoding="utf-8") as f:
        for i, piece in enumerate(chunk(f.read())):
            docs.append(piece)
            ids.append(f"{os.path.basename(path)}-{i}")

collection.upsert(documents=docs, ids=ids)
print("Stored", collection.count(), "chunks")