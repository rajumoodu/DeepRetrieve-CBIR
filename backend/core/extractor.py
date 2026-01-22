import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_pre
from tensorflow.keras.applications.resnet50 import preprocess_input as res_pre
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_pre
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from PIL import Image

class FeatureExtractor:
    def __init__(self):
        self.models = {}
        self.preprocessors = {
            "vgg16": vgg_pre,
            "resnet50": res_pre,
            "mobilenetv2": mob_pre
        }
        
    def get_model(self, model_name):
        model_name = model_name.lower()
        if model_name in self.models:
            return self.models[model_name]
            
        print(f"Loading model: {model_name}...")
        if model_name == "vgg16":
            base_model = VGG16(weights='imagenet', include_top=False, pooling='avg')
        elif model_name == "resnet50":
            base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
        elif model_name == "mobilenetv2":
            base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
        else:
            raise ValueError(f"Model {model_name} not supported")
            
        self.models[model_name] = base_model
        return base_model

    def extract(self, img_path, model_name="vgg16"):
        model = self.get_model(model_name)
        preprocess = self.preprocessors[model_name.lower()]
        
        # Load and resize image
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess(x)
        
        # Extract features
        features = model.predict(x)
        features = features.flatten()
        
        # L2 Normalization
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
            
        return features
