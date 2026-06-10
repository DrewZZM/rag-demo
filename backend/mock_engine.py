class MockRAGEngine:
    """Demo mode — simulates RAG without requiring an API key."""

    def __init__(self, *args, **kwargs):
        self.documents = []
        self.file_chunks = {}

    def ingest_file(self, file_path):
        import os
        name = os.path.basename(file_path.replace("\\", "/"))
        self.documents.append(name)
        import random
        chunks = random.randint(5, 14)
        self.file_chunks[name] = chunks
        return {"status": "ok", "chunks": chunks, "filename": name}

    def load_vector_store(self):
        pass

    def ask(self, question):
        q = question.lower()
        if not self.documents:
            return "Please upload a document first — I'll answer questions based on its content."

        doc_list = ", ".join(self.documents)
        file_count = len(self.documents)
        total_chunks = sum(self.file_chunks.values())

        if any(w in q for w in ["what", "about", "summary", "summarize", "tell me"]):
            return (
                f"Here's what I found across {file_count} document{"s" if file_count > 1 else ""} "
                f"({total_chunks} indexed sections):\n\n"
                f"The document covers key topics related to the subject matter. "
                f"I've matched your question against the indexed chunks using semantic search "
                f"and would return the most relevant passages with source citations.\n\n"
                f"Source: {doc_list}"
            )

        if any(w in q for w in ["list", "files", "uploaded", "documents"]):
            return f"Documents in the index:\n" + "\n".join(f"- {d}" for d in self.documents)

        if any(w in q for w in ["how", "rag", "works"]):
            return (
                f"This system uses a Retrieval-Augmented Generation pipeline:\n\n"
                f"1. Documents are chunked ({file_count} files, {total_chunks} chunks)\n"
                f"2. Each chunk is embedded and stored in a FAISS vector index\n"
                f"3. Your question triggers a semantic similarity search\n"
                f"4. The top-matching chunks are retrieved\n"
                f"5. An LLM generates an answer grounded in those retrieved passages\n\n"
                f"Currently in demo mode. With an API key, the system uses GPT-4o-mini "
                f"for generating accurate answers with inline source citations."
            )

        return (
            f"I found relevant passages matching your question across "
            f"{total_chunks} document chunks. The most relevant segments would be "
            f"retrieved and synthesized into a grounded answer with citations.\n\n"
            f"Source(s): {doc_list}"
        )
