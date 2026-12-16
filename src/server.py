import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src import rag

app = FastAPI()
STATIC = Path(__file__).resolve().parent.parent / "static"


class Ask(BaseModel):
    question: str
    pdfs: list[str]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/pdfs")
def list_pdfs():
    return rag.list_pdfs()


@app.post("/api/pdfs")
def upload(file: UploadFile):
    name = Path(file.filename).name
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(file.file.read())
        try:
            count = rag.ingest(path)
        except ValueError as e:
            raise HTTPException(400, str(e))
    return {"name": name, "chunks": count}


@app.delete("/api/pdfs/{name}")
def remove(name: str):
    rag.delete(name)
    return {"deleted": name}


@app.post("/api/ask")
def ask(body: Ask):
    answer, chunks = rag.answer(body.question, body.pdfs)
    return {"answer": answer, "chunks": chunks}
