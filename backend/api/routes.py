from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
import os
import shutil
from backend.core.search import SearchEngine

router = APIRouter()

search_engine = SearchEngine()

UPLOAD_DIR = "backend/data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.get("/models")
def get_models():
    return {"models": ["vgg16", "resnet50", "mobilenetv2"]}

@router.post("/upload")
def upload_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    filename = file.filename
    file_path = os.path.join(UPLOAD_DIR, filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": filename}

@router.post("/search")
def search_image(filename: str = Form(...), model: str = Form(...), metric: str = Form(...), top_k: int = Form(...)):
    query_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(query_path):
        raise HTTPException(status_code=404, detail="Uploaded file not found")
    results = search_engine.search(query_path, model, metric, top_k)
    return results

@router.post("/index")
def index_dataset(model: str = Form(...)):
    if model == "all":
        counts = search_engine.index_all()
    else:
        counts = search_engine.index(model)
    return {"counts": counts}

@router.get("/evaluate")
def evaluate_model(model: str = Query(...)):
    results = search_engine.evaluate(model)
    return results