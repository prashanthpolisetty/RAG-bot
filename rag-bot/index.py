import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from utils.ingestion import process_directory

# Suppress ChromaDB telemetry noise
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

CHROMA_DB_DIR = "./vectordb"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class LocalEmbeddings(Embeddings):
    """
    Custom embeddings class using SentenceTransformer directly,
    bypassing LangChain's HuggingFaceEmbeddings wrapper which
    is incompatible with newer PyTorch versions (meta tensor issue).
    """
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(text, show_progress_bar=False, convert_to_numpy=True).tolist()


_cached_embeddings = None

def get_embeddings():
    global _cached_embeddings
    if _cached_embeddings is None:
        _cached_embeddings = LocalEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _cached_embeddings

def build_vector_store(data_directory="./data", *, session=False, skipped=None):
    """Keep web collections separate from the persistent local CLI index."""
    from uuid import uuid4

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = []
    for filename, page, text in process_directory(data_directory, skipped):
        for i, chunk in enumerate(splitter.split_text(text)):
            metadata = {"source": filename, "chunk": i}
            if page is not None:
                metadata["page"] = page
            docs.append(Document(page_content=chunk, metadata=metadata))
    if not docs:
        return None

    embeddings = get_embeddings()
    if session:
        db = Chroma(collection_name="session_" + uuid4().hex,
                    embedding_function=embeddings)
        try:
            db.add_documents(docs)
        except Exception:
            db.delete_collection()
            raise
        return db
    if os.path.isdir(CHROMA_DB_DIR):
        Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings).delete_collection()
    return Chroma.from_documents(docs, embedding=embeddings, persist_directory=CHROMA_DB_DIR)


if __name__ == "__main__":
    skipped = []
    db = build_vector_store(skipped=skipped)
    print("Index built." if db is not None else "No readable documents.")
    if skipped:
        print("Skipped:", skipped)
