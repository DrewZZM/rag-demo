import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores.faiss import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

VECTOR_STORE_PATH = "data/vector_store"

class RAGEngine:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            openai_api_key=api_key,
            temperature=0.1
        )
        self.vector_store = None
        self.retrieval_chain = None

    def ingest_file(self, file_path: str) -> dict:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            return {"error": f"Unsupported file type: {ext}"}

        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)

        self.vector_store.save_local(VECTOR_STORE_PATH)
        return {"status": "ok", "chunks": len(chunks), "filename": os.path.basename(file_path)}

    def load_vector_store(self):
        if os.path.exists(VECTOR_STORE_PATH):
            self.vector_store = FAISS.load_local(
                VECTOR_STORE_PATH, 
                self.embeddings,
                allow_dangerous_deserialization=True
            )

    def ask(self, question: str) -> str:
        if self.vector_store is None:
            self.load_vector_store()
        if self.vector_store is None:
            return "No documents have been uploaded yet. Please upload a document first."

        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant. Answer the user'\''s question based ONLY on the provided context.
If the answer cannot be found in the context, say "I don't have enough information to answer that."
Always cite the source document name at the end of your answer.

Context:
{context}"""),
            ("human", "{input}")
        ])

        combine_docs_chain = create_stuff_documents_chain(self.llm, prompt)
        self.retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

        result = self.retrieval_chain.invoke({"input": question})
        return result["answer"]
