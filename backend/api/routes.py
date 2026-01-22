from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
from ..core.search import SearchEngine

router = APIRouter()
search_engine = SearchEngine()

UPLOAD_DIR = "backend/data/uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

@router.get("/models")
async def get_models():
    return {"models": ["vgg16", "resnet50", "mobilenetv2"]}

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "path": file_path}

@router.post("/search")
async def search(
    filename: str = Form(...),
    model: str = Form("vgg16"),
    metric: str = Form("cosine"),
    top_k: int = Form(5)
):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Query image not found")
        
    try:
        result = search_engine.search(file_path, model, metric, top_k)
        
        # Post-process results to be relative URLs if possible
        # We will handle absolute path to URL conversion in the frontend or here
        # For now, sending absolute paths, backend/main.py will serve /static
        return result
    except Exception as e:
        print(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/evaluate")
async def evaluate(model: str = "vgg16"):
    try:
        metrics = search_engine.evaluate(model)
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/index")
async def index_dataset(model: str = Form("all")):
    try:
        if model == "all":
            results = search_engine.index_all()
            return {"message": "All models indexed successfully", "counts": results}
        else:
            count = search_engine.index_dataset(model)
            return {"message": "Indexing complete", "count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
