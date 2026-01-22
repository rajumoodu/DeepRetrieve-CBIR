import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.metrics import average_precision_score
from .extractor import FeatureExtractor
import time
import glob

class SearchEngine:
    def __init__(self, dataset_path="dataset", features_dir="backend/data/features"):
        self.dataset_path = dataset_path
        self.features_dir = features_dir
        self.extractor = FeatureExtractor()
        
        if not os.path.exists(self.features_dir):
            os.makedirs(self.features_dir)
            
    def _get_feature_path(self, model_name):
        return os.path.join(self.features_dir, f"features_{model_name}.npy")
        
    def _get_paths_path(self, model_name):
        return os.path.join(self.features_dir, f"paths_{model_name}.npy")

    def index_dataset(self, model_name="vgg16"):
        """Extract features for all images in the dataset and save them."""
        print(f"Indexing dataset for {model_name}...")
        features = []
        image_paths = []
        labels = []
        
        # Walk through dataset
        if not os.path.exists(self.dataset_path):
            print(f"Dataset path {self.dataset_path} not found!")
            return 0

        for category in os.listdir(self.dataset_path):
            category_path = os.path.join(self.dataset_path, category)
            if not os.path.isdir(category_path):
                continue
                
            for img_name in os.listdir(category_path):
                img_path = os.path.join(category_path, img_name)
                # check extension
                if img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    try:
                        feat = self.extractor.extract(img_path, model_name)
                        if feat is not None:
                            features.append(feat)
                            image_paths.append(os.path.abspath(img_path))
                            labels.append(category)
                    except Exception as e:
                        print(f"Error indexing {img_path}: {e}")
                        
        if not features:
            print("No images found in dataset!")
            return 0

        features = np.array(features)
        image_paths = np.array(image_paths)
        
        np.save(self._get_feature_path(model_name), features)
        np.save(self._get_paths_path(model_name), image_paths)
        print(f"Saved {len(features)} features for {model_name}")
        
        return len(image_paths)

    def index_all(self):
        """Index dataset for all available models."""
        results = {}
        for model in ["vgg16", "resnet50", "mobilenetv2"]:
            count = self.index_dataset(model)
            results[model] = count
        return results

    def load_index(self, model_name):
        feat_path = self._get_feature_path(model_name)
        paths_path = self._get_paths_path(model_name)
        
        if not os.path.exists(feat_path) or not os.path.exists(paths_path):
            return None, None
            
        return np.load(feat_path), np.load(paths_path, allow_pickle=True)

    def search(self, query_img_path, model_name="vgg16", metric="cosine", top_k=5):
        features, paths = self.load_index(model_name)
        if features is None:
            # Try to index if missing
            print(f"Index not found for {model_name}, indexing now...")
            self.index_dataset(model_name)
            features, paths = self.load_index(model_name)
            
        if features is None or len(features) == 0:
            return []

        start_time = time.time()
        query_feat = self.extractor.extract(query_img_path, model_name)
        
        if metric == "cosine":
            # Cosine similarity
            scores = cosine_similarity([query_feat], features)[0]
            # Higher is better
            top_indices = scores.argsort()[::-1][:top_k]
            results_scores = scores[top_indices]
        else:
            # Euclidean distance
            dists = euclidean_distances([query_feat], features)[0]
            # Lower is better
            top_indices = dists.argsort()[:top_k]
            # Convert distance to similarity score approx for UI (1 / (1 + dist))
            results_scores = 1 / (1 + dists[top_indices])
            
        retrieval_time = (time.time() - start_time) * 1000 # ms
        
        results = []
        for i, idx in enumerate(top_indices):
            results.append({
                "path": str(paths[idx]),
                "score": float(results_scores[i]),
                "label": os.path.basename(os.path.dirname(paths[idx])) # assuming dataset/label/img
            })
            
        return {
            "results": results,
            "metrics": {
                "time_ms": retrieval_time
            }
        }

    def evaluate(self, model_name="vgg16"):
        """
        Evaluate standard metrics: Accuracy, Precision, Recall, mAP.
        This is a simplified evaluation:
        For each image in dataset, use it as query, retrieve top K, 
        check if retrieved images belong to same category.
        """
        features, paths = self.load_index(model_name)
        if features is None:
            return {}

        # Parse labels from paths
        labels = [os.path.basename(os.path.dirname(p)) for p in paths]
        unique_labels = list(set(labels))
        
        precisions = []
        recalls = []
        avg_precisions = [] # for mAP
        
        # Cosine matrix
        sim_matrix = cosine_similarity(features)
        
        top_k = 5
        
        for i in range(len(features)):
            query_label = labels[i]
            
            # Sort by similarity, exclude self (index i)
            scores = sim_matrix[i]
            # Set self similarity to -1 to ignore
            scores[i] = -1
            
            sorted_indices = scores.argsort()[::-1]
            top_indices = sorted_indices[:top_k]
            
            # Ground truth: images with same label
            relevant_indices = [idx for idx, lbl in enumerate(labels) if lbl == query_label and idx != i]
            total_relevant = len(relevant_indices)
            
            if total_relevant == 0:
                continue
                
            # Retrieved relevant
            retrieved_relevant = 0
            for idx in top_indices:
                if labels[idx] == query_label:
                    retrieved_relevant += 1
            
            precision = retrieved_relevant / top_k
            recall = retrieved_relevant / total_relevant
            
            precisions.append(precision)
            recalls.append(recall)
            
            # calculate AP
            # Average Precision: average of precision at each relevant document retrieved
            running_correct = 0
            ap_sum = 0
            for k, idx in enumerate(top_indices):
                if labels[idx] == query_label:
                    running_correct += 1
                    ap_sum += running_correct / (k + 1)
            
            if retrieved_relevant > 0:
                avg_precisions.append(ap_sum / total_relevant) # Standard def divides by Total Relevant
            else:
                avg_precisions.append(0)

        return {
            "accuracy": np.mean(precisions), # Roughly precision at K
            "precision": np.mean(precisions),
            "recall": np.mean(recalls),
            "mAP": np.mean(avg_precisions)
        }
