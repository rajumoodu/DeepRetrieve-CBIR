from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.api.routes import router
import os

app = FastAPI(title="CBIR API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Router
app.include_router(router, prefix="/api")

# Serve dataset images statically
# We mount the dataset folder to /images
# Note: dataset path is hardcoded in search engine as 'dataset', so we mount that relative path
dataset_path = os.path.abspath("dataset")
if os.path.exists(dataset_path):
    app.mount("/images", StaticFiles(directory=dataset_path), name="images")

# Serve query images as well
upload_path = os.path.abspath("backend/data/uploads")
if os.path.exists(upload_path):
    app.mount("/uploads", StaticFiles(directory=upload_path), name="uploads")

@app.get("/")
def read_root():
    return FileResponse("backend/templates/index.html")
