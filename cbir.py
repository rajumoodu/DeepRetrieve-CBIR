import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from tkinter import Tk, Button, Label, filedialog

# CNN imports will come after model selection







DATASET_PATH = "dataset"
IMG_SIZE = (224, 224)

image_paths = []
image_labels = []

print("Loading dataset images...")

for category in os.listdir(DATASET_PATH):
    category_path = os.path.join(DATASET_PATH, category)

    if os.path.isdir(category_path):
        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)

            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.resize(img, IMG_SIZE)

            image_paths.append(img_path)
            image_labels.append(category)

print("Dataset loading completed!")
print("Total images loaded:", len(image_paths))
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_pre
from tensorflow.keras.applications.resnet50 import preprocess_input as res_pre
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_pre
from tensorflow.keras.models import Model

# ---------------- MODEL SELECTION ----------------
print("\nChoose CNN Model for feature extraction:")
print("1. VGG16")
print("2. ResNet50")
print("3. MobileNetV2")
choice = input("Enter choice (1/2/3): ")

if choice == "1":
    base_model = VGG16(weights='imagenet', include_top=False)
    preprocess = vgg_pre
    model_name = "VGG16"

elif choice == "2":
    base_model = ResNet50(weights='imagenet', include_top=False)
    preprocess = res_pre
    model_name = "ResNet50"

else:
    base_model = MobileNetV2(weights='imagenet', include_top=False)
    preprocess = mob_pre
    model_name = "MobileNetV2"
    FEATURE_FILE = f"features_{model_name}.npy"
PATHS_FILE = f"paths_{model_name}.npy"


model = Model(inputs=base_model.input, outputs=base_model.output)
print(f"Using model: {model_name}")
FEATURE_FILE = f"features_{model_name}.npy"
PATHS_FILE = f"paths_{model_name}.npy"
# Create Keras model object
model = Model(inputs=base_model.input, outputs=base_model.output)
print(f"Using model: {model_name}")


# ---------------- FEATURE EXTRACTION FUNCTION ----------------
def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Warning: Could not read", img_path)
        return None
    img = cv2.resize(img, (224, 224))
    img = np.expand_dims(img, axis=0)
    img = preprocess(img)
    features = model.predict(img)
    return features.flatten()

# ---------------- EXTRACT FEATURES FOR DATASET ----------------
print("\nExtracting features from dataset images...")

dataset_features = []
dataset_image_paths = []

if os.path.exists(FEATURE_FILE) and os.path.exists(PATHS_FILE):
    print("Loading saved dataset features...")
    dataset_features = np.load(FEATURE_FILE)
    dataset_image_paths = np.load(PATHS_FILE, allow_pickle=True)
else:
    print("Extracting dataset features (first time)...")
    dataset_features = []
    dataset_image_paths = []

    for img_path in image_paths:
        feat = extract_features(img_path)
        if feat is not None:
            dataset_features.append(feat)
            dataset_image_paths.append(img_path)

    dataset_features = np.array(dataset_features)
    dataset_image_paths = np.array(dataset_image_paths)

    np.save(FEATURE_FILE, dataset_features)
    np.save(PATHS_FILE, dataset_image_paths)

    print("Dataset features saved!")
    # ---------------- GUI FUNCTIONS ----------------
def run_cbir(query_image_path):
    query_feature = extract_features(query_image_path)

    if query_feature is None:
        print("Invalid query image")
        return

    similarity_scores = cosine_similarity(
        [query_feature], dataset_features
    )[0]

    TOP_K = 5
    top_indices = similarity_scores.argsort()[::-1][:TOP_K]

    print("\nTop 5 Similar Images:")
    for i, idx in enumerate(top_indices, start=1):
        print(f"{i}. {dataset_image_paths[idx]} | Score: {similarity_scores[idx]:.4f}")

    plt.figure(figsize=(15, 5))
    for i, idx in enumerate(top_indices):
        img = cv2.imread(dataset_image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(1, TOP_K, i + 1)
        plt.imshow(img)
        plt.axis("off")

    plt.suptitle("CBIR Result")
    plt.show()


def select_query_image():
    file_path = filedialog.askopenfilename(
        title="Select Query Image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if file_path:
        run_cbir(file_path)
        # ---------------- GUI ----------------
root = Tk()
root.title("CBIR System")
root.geometry("300x150")

label = Label(root, text="Content Based Image Retrieval", font=("Arial", 12))
label.pack(pady=10)

btn = Button(root, text="Select Query Image", command=select_query_image)
btn.pack(pady=10)

root.mainloop()




 
