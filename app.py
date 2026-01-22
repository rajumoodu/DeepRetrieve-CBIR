import streamlit as st
import os
from PIL import Image
from backend.core.search import SearchEngine

# Initialize search engine
search_engine = SearchEngine()

st.title("DeepRetrieve: Content-Based Image Retrieval System")

# Buttons
col1, col2 = st.columns(2)
with col1:
    if st.button("Extract Features (All Models)"):
        with st.spinner("Indexing dataset for all models..."):
            results = search_engine.index_all()
        st.success(f"Indexing complete: {results}")

with col2:
    if st.button("Evaluate Model"):
        eval_results = search_engine.evaluate("vgg16")  # Default to vgg16, or add select
        st.write(f"Precision: {eval_results['precision']:.4f}")
        st.write(f"Recall: {eval_results['recall']:.4f}")
        st.write(f"mAP: {eval_results['mAP']:.4f}")

# Query Image
st.subheader("Query Image")
query_img = st.file_uploader("No file chosen", type=["jpg", "png", "jpeg"])
if query_img:
    st.image(query_img, caption=f"{query_img.name}")

# Model and Metric
col3, col4, col5 = st.columns(3)
with col3:
    model = st.selectbox("Model", ["VGG16", "ResNet50", "MobileNetV2"]).lower()
with col4:
    metric = st.selectbox("Metric", ["cosine", "euclidean"])
with col5:
    top_k = st.number_input("Top K:", min_value=1, max_value=10, value=5)

# Retrieve Images
if st.button("Retrieve Images"):
    if query_img:
        # Save uploaded image temporarily
        temp_path = f"temp_{query_img.name}"
        with open(temp_path, "wb") as f:
            f.write(query_img.getbuffer())
        
        # Search
        results = search_engine.search(temp_path, model, metric, top_k)
        
        st.write(f"{len(results['results'])} results found")
        st.write(f"Time: {results['metrics']['time_ms']}ms")
        st.write(f"Metric: {metric}")
        
        # Display results
        cols = st.columns(top_k)
        for i, res in enumerate(results["results"]):
            img_path = res["path"]
            if os.path.exists(img_path):
                img = Image.open(img_path)
                cols[i].image(img, caption=f"{res['label']}\nScore: {res['score']:.4f}")
        
        # Clean up temp file
        os.remove(temp_path)
    else:
        st.error("Upload a query image first")