import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_ollama import ChatOllama
import chromadb
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4")

app = FastAPI(title="ProfTalk", description="Ask questions about McMaster University professors")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)

chroma_client = chromadb.PersistentClient(path="prof_db")
collection = chroma_client.get_or_create_collection(name="professors")


class Query(BaseModel):
    question: str


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/ask")
def ask(_query: Query):
    # TODO: semantic search over collection, pass results to LLM, return answer with citations
    return {"answer": "Not implemented yet", "sources": []}


@app.get("/professors")
def list_professors():
    # TODO: return professor metadata from ChromaDB
    return {"professors": []}
