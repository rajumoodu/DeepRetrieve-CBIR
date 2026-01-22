import streamlit as st
import os
from PIL import Image
from backend.core.search import SearchEngine

# Initialize search engine
search_engine = SearchEngine()

st.title("DeepRetrieve: Content-Based Image Retrieval")

# Model selection
model = st.selectbox("Select Model", ["vgg16", "resnet50", "mobilenetv2"])

# Metric selection
metric = st.selectbox("Similarity Metric", ["cosine", "euclidean"])

# Query image upload
query_img = st.file_uploader("Upload Query Image", type=["jpg", "png", "jpeg"])

if query_img:
    # Save uploaded image temporarily
    temp_path = f"temp_{query_img.name}"
    with open(temp_path, "wb") as f:
        f.write(query_img.getbuffer())
    
    # Search
    results = search_engine.search(temp_path, model, metric)
    
    st.subheader("Similar Images")
    cols = st.columns(5)
    for i, res in enumerate(results["results"]):
        img_path = res["path"]
        if os.path.exists(img_path):
            img = Image.open(img_path)
            cols[i].image(img, caption=f"Score: {res['score']:.4f}", use_column_width=True)
    
    # Clean up temp file
    os.remove(temp_path)

# Evaluation section
st.subheader("Model Accuracy")
if st.button("Evaluate Model"):
    eval_results = search_engine.evaluate(model)
    st.write(f"**Precision:** {eval_results['precision']:.4f}")
    st.write(f"**Recall:** {eval_results['recall']:.4f}")
    st.write(f"**mAP:** {eval_results['mAP']:.4f}")