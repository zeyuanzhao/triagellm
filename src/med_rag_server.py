# CUDA_VISIBLE_DEVICES=3,4,5,6,7 python -m uvicorn MedRAG:app --host 127.0.0.1 --port 8000 --workers 1


from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import asyncio
from src.med_llm import MedRAGRetrieverSystem

app = FastAPI()
lock = asyncio.Lock()
retriever_system = None

class RetrieveRequest(BaseModel):
    queries: List[str]
    k: int = 32
    batch_size: int = 128

@app.on_event("startup")
async def startup_event():
    global retriever_system
    retriever_system = MedRAGRetrieverSystem(
        embedding_model="ncbi/MedCPT-Query-Encoder",
        corpus_name="MedCorp",
        db_dir="./MedRAG/corpus",
        index_gpus=[1,2,3,4]
    )

@app.post("/retrieve")
async def retrieve(req: RetrieveRequest):
    async with lock:
        texts, scores = retriever_system.retrieve(req.queries, k=req.k, batch_size=req.batch_size) # type: ignore
    return {"texts": texts, "scores": scores}
