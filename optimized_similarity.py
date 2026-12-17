#!/usr/bin/env python3
"""
Optimized Real Photo Similarity System
Fast and accurate similarity matching using your real photos
"""

import os
import cv2
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
try:
    from keras.applications import MobileNetV2
    from keras.applications.mobilenet_v2 import preprocess_input
except (ImportError, ModuleNotFoundError):
    import tensorflow as tf
    MobileNetV2 = tf.keras.applications.MobileNetV2
    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

class OptimizedSimilarityPredictor:
    def __init__(self):
        self.feature_database = {}
        self.image_info = {}
        self.model = None
        self.load_model()
        self.load_or_create_database()
    
    def load_model(self):
        """Load MobileNetV2 for feature extraction"""
        if self.model is None:
            print("Loading MobileNetV2 for feature extraction...")
            self.model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
            print("Model loaded successfully!")
    
    def extract_features(self, image_array):
        """Extract features from image using MobileNetV2"""
        try:
            # Ensure image is RGB
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                resized = cv2.resize(image_array, (224, 224))
            else:
                if len(image_array.shape) == 2:
                    image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
                resized = cv2.resize(image_array, (224, 224))
            
            # Preprocess for MobileNetV2
            processed = preprocess_input(resized.astype(np.float32))
            processed = np.expand_dims(processed, axis=0)
            
            # Extract features
            features = self.model.predict(processed, verbose=0)
            return features.flatten()
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def load_or_create_database(self):
        """Load existing database or create new one"""
        if os.path.exists('real_photo_features.pkl'):
            print("Loading existing feature database...")
            if self.load_database():
                return
        
        print("Creating new feature database from real photos...")
        self.create_database()
    
    def _iter_class_dirs(self, dataset_dir, recursive):
        """Yield class dirs named like Plant___Disease."""
        if not os.path.exists(dataset_dir):
            return

        if not recursive:
            for name in os.listdir(dataset_dir):
                p = os.path.join(dataset_dir, name)
                if os.path.isdir(p) and '___' in os.path.basename(p):
                    yield p
            return

        for root, dirs, _files in os.walk(dataset_dir):
            if '___' in os.path.basename(root):
                yield root

    def create_database(
        self,
        dataset_dir=None,
        supported_crops=None,
        recursive=True,
        max_images_total=2000,
        max_images_per_class=250,
        verbose=False
    ):
        """Create feature database from real photos with practical limits."""
        train_dir = dataset_dir or os.environ.get("REAL_PHOTO_DATASET_DIR") or "data/train"

        if not os.path.exists(train_dir):
            print(f"Training directory {train_dir} does not exist")
            return

        # Supported crops for similarity matching (all 19 trained crops)
        supported_crops = supported_crops or [
            'Apple', 'Banana', 'Blueberry', 'Cherry', 'Corn', 'Cotton', 'Grape',
            'Mango', 'Orange', 'Peach', 'Pepper', 'Potato', 'Raspberry', 'Rice',
            'Soybean', 'Squash', 'Strawberry', 'Tomato', 'Wheat'
        ]

        # Rebuild from scratch
        self.feature_database = {}
        self.image_info = {}

        class_dirs = list(self._iter_class_dirs(train_dir, recursive=recursive))
        if not class_dirs:
            print(f"No class directories found under '{train_dir}'")
            return

        total_added = 0
        for class_dir in class_dirs:
            if max_images_total and total_added >= max_images_total:
                break

            disease_dir = os.path.basename(class_dir)
            parts = disease_dir.split('___')
            if len(parts) != 2:
                continue

            plant, disease = parts[0], parts[1]
            if supported_crops and not any(plant.startswith(crop) for crop in supported_crops):
                continue

            if verbose:
                print(f"Processing {plant} - {disease}...")

            class_added = 0
            for filename in os.listdir(class_dir):
                if max_images_total and total_added >= max_images_total:
                    break
                if max_images_per_class and class_added >= max_images_per_class:
                    break
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                    continue

                image_path = os.path.join(class_dir, filename)
                try:
                    image = cv2.imread(image_path)
                    if image is None:
                        continue
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    features = self.extract_features(image_rgb)
                    if features is None:
                        continue

                    key = f"{plant}_{disease}_{filename}"
                    self.feature_database[key] = features
                    self.image_info[key] = {
                        'plant': plant,
                        'disease': disease,
                        'path': image_path,
                        'filename': filename
                    }
                    total_added += 1
                    class_added += 1
                except Exception as e:
                    print(f"Error loading {image_path}: {e}")

        print(f"Created database with {len(self.feature_database)} real photos")
        self.save_database()
    
    def add_image_to_database(self, image_path, plant, disease):
        """Add a single image to the feature database"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return False
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Extract features
            features = self.extract_features(image_rgb)
            if features is None:
                return False
            
            # Store features
            filename = os.path.basename(image_path)
            key = f"{plant}_{disease}_{filename}"
            self.feature_database[key] = features
            self.image_info[key] = {
                'plant': plant,
                'disease': disease,
                'path': image_path,
                'filename': filename
            }
            
            # Save database
            self.save_database()
            print(f"Added image to feature database: {key}")
            return True
            
        except Exception as e:
            print(f"Error adding image to database: {e}")
            return False
    
    def save_database(self):
        """Save the feature database"""
        database = {
            'features': self.feature_database,
            'info': self.image_info
        }
        
        with open('real_photo_features.pkl', 'wb') as f:
            pickle.dump(database, f)
        print("Feature database saved successfully")
    
    def load_database(self):
        """Load the feature database"""
        try:
            with open('real_photo_features.pkl', 'rb') as f:
                database = pickle.load(f)
            
            self.feature_database = database['features']
            self.image_info = database['info']
            
            print(f"Loaded feature database with {len(self.feature_database)} photos")
            return True
        except Exception as e:
            print(f"Error loading database: {e}")
            return False
    
    def _normalize_plant_label(self, plant_name):
        """Normalize dataset/user plant names (e.g., 'Corn_(maize)' -> 'corn')."""
        if not plant_name:
            return ''
        lower = plant_name.strip().lower()
        if lower.startswith('corn'):
            return 'corn'
        if lower.startswith('cherry'):
            return 'cherry'
        if lower.startswith('pepper'):
            return 'pepper'
        return lower

    def find_most_similar(self, query_image, query_features=None):
        """Find the most similar image from real photos"""
        try:
            if not self.feature_database:
                print("No feature database available")
                return None
            
            # Extract features from query image
            if query_features is None:
                query_features = self.extract_features(query_image)
            if query_features is None:
                return None
            
            # Calculate similarities
            similarities = {}
            for key, features in self.feature_database.items():
                similarity = cosine_similarity(query_features.reshape(1, -1), features.reshape(1, -1))[0][0]
                similarities[key] = similarity
            
            # Check if we have any similarities
            if not similarities:
                print("No similarities found in database")
                return None
            
            # Find most similar
            most_similar_key = max(similarities, key=similarities.get)
            similarity_score = similarities[most_similar_key]
            
            return {
                'key': most_similar_key,
                'similarity': similarity_score,
                'plant': self.image_info[most_similar_key]['plant'],
                'disease': self.image_info[most_similar_key]['disease'],
                'path': self.image_info[most_similar_key]['path'],
                'filename': self.image_info[most_similar_key]['filename']
            }
            
        except Exception as e:
            print(f"Error finding similar image: {e}")
            return None
    
    def predict_from_similarity(self, image_array, user_plant_type=None):
        """Make prediction based on most similar real photo"""
        try:
            query_features = self.extract_features(image_array)
            if query_features is None:
                return None

            similar = None
            # If user provided plant type, prioritize it
            if user_plant_type:
                user_plant_similar = self.find_most_similar_by_plant(
                    image_array, user_plant_type, query_features=query_features
                )
                if user_plant_similar and user_plant_similar['similarity'] > 0.3:
                    similar = user_plant_similar

            if similar is None:
                similar = self.find_most_similar(image_array, query_features=query_features)
                if similar is None:
                    return None
            
            # Determine if healthy
            is_healthy = 'healthy' in similar['disease'].lower()
            
            # Calculate confidence based on similarity score
            confidence = min(0.98, max(0.7, similar['similarity']))
            
            return {
                'prediction': similar['disease'],
                'confidence': confidence,
                'is_healthy': is_healthy,
                'plant_type': similar['plant'],
                'similarity_score': similar['similarity'],
                'similar_image': similar['filename'],
                'method': 'real_photo_similarity'
            }
            
        except Exception as e:
            print(f"Error in similarity prediction: {e}")
            return None
    
    def find_most_similar_by_plant(self, query_image, plant_type, query_features=None):
        """Find most similar image from specific plant type"""
        try:
            if not self.feature_database:
                return None
            
            # Extract features from query image
            if query_features is None:
                query_features = self.extract_features(query_image)
            if query_features is None:
                return None
            
            target_plant = self._normalize_plant_label(plant_type)
            # Calculate similarities only for the specified plant type
            similarities = {}
            for key, features in self.feature_database.items():
                if self._normalize_plant_label(self.image_info[key]['plant']) == target_plant:
                    similarity = cosine_similarity(query_features.reshape(1, -1), features.reshape(1, -1))[0][0]
                    similarities[key] = similarity
            
            if not similarities:
                return None
            
            # Find most similar
            most_similar_key = max(similarities, key=similarities.get)
            similarity_score = similarities[most_similar_key]
            
            return {
                'key': most_similar_key,
                'similarity': similarity_score,
                'plant': self.image_info[most_similar_key]['plant'],
                'disease': self.image_info[most_similar_key]['disease'],
                'path': self.image_info[most_similar_key]['path'],
                'filename': self.image_info[most_similar_key]['filename']
            }
            
        except Exception as e:
            print(f"Error finding similar image by plant: {e}")
            return None

def test_similarity_system():
    """Test the similarity system"""
    print("Testing Optimized Real Photo Similarity System")
    print("=" * 60)
    
    predictor = OptimizedSimilarityPredictor()
    
    # Test with a sample image
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    result = predictor.predict_from_similarity(test_image)
    
    if result:
        print("✅ Similarity system working!")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Plant Type: {result['plant_type']}")
        print(f"Similarity Score: {result['similarity_score']:.3f}")
        print(f"Similar Image: {result['similar_image']}")
    else:
        print("❌ Similarity system failed")

if __name__ == "__main__":
    test_similarity_system()
