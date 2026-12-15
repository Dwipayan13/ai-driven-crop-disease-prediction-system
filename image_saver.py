"""
Image Saver Module
Saves user-uploaded images to the database when predictions match
"""

import os
import numpy as np
from PIL import Image
from datetime import datetime
import hashlib

# Try to import imagehash, fallback to basic hashing if not available
try:
    from imagehash import average_hash, phash, hex_to_hash
    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False
    print("Warning: imagehash not available. Install with: pip install imagehash")

class ImageSaver:
    """Handles saving user images to the training database"""
    
    def __init__(self, base_dir='data/train'):
        self.base_dir = base_dir
        self.ensure_base_dir()
    
    def ensure_base_dir(self):
        """Ensure base directory exists"""
        if not os.path.exists(self.base_dir):
            os.makedirs(self.base_dir, exist_ok=True)
    
    def save_image_to_database(self, image, predicted_class, confidence, min_confidence=0.7, replace_duplicate=True):
        """
        Save image to database if confidence is high enough
        Checks for duplicates and replaces if found
        
        Args:
            image: PIL Image object
            predicted_class: Predicted disease class (e.g., 'Apple___Apple_scab')
            confidence: Prediction confidence (0-1)
            min_confidence: Minimum confidence to save (default: 0.7)
            replace_duplicate: If True, replace duplicate images (default: True)
        
        Returns:
            dict: Result with success status and file path
        """
        try:
            # Only save if confidence is high enough
            if confidence < min_confidence:
                return {
                    'success': False,
                    'message': f'Confidence {confidence:.2f} below threshold {min_confidence}',
                    'path': None,
                    'is_duplicate': False
                }
            
            # Check for duplicate images first
            duplicate_check = self.check_duplicate_image(image, predicted_class)
            
            if duplicate_check['is_duplicate']:
                if replace_duplicate:
                    # Replace existing duplicate image
                    existing_path = duplicate_check['existing_path']
                    if self.replace_existing_image(existing_path, image):
                        return {
                            'success': True,
                            'message': f'Replaced duplicate image in {predicted_class}',
                            'path': existing_path,
                            'filename': os.path.basename(existing_path),
                            'directory': os.path.dirname(existing_path),
                            'is_duplicate': True,
                            'similarity': duplicate_check['similarity']
                        }
                    else:
                        return {
                            'success': False,
                            'message': 'Failed to replace duplicate image',
                            'path': None,
                            'is_duplicate': True
                        }
                else:
                    # Skip saving duplicate
                    return {
                        'success': False,
                        'message': f'Duplicate image found (similarity: {duplicate_check["similarity"]:.2%})',
                        'path': duplicate_check['existing_path'],
                        'is_duplicate': True,
                        'similarity': duplicate_check['similarity']
                    }
            
            # No duplicate found, save new image
            # Create directory path based on predicted class
            disease_dir = os.path.join(self.base_dir, predicted_class)
            
            # Create directory if it doesn't exist
            os.makedirs(disease_dir, exist_ok=True)
            
            # Generate unique filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'user_upload_{timestamp}.jpg'
            file_path = os.path.join(disease_dir, filename)
            
            # Handle filename conflicts (shouldn't happen with timestamp, but just in case)
            counter = 1
            while os.path.exists(file_path):
                filename = f'user_upload_{timestamp}_{counter}.jpg'
                file_path = os.path.join(disease_dir, filename)
                counter += 1
            
            # Convert PIL image to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Save image
            image.save(file_path, 'JPEG', quality=95)
            
            return {
                'success': True,
                'message': f'Image saved to {predicted_class}',
                'path': file_path,
                'filename': filename,
                'directory': disease_dir,
                'is_duplicate': False
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error saving image: {e}',
                'path': None,
                'is_duplicate': False
            }
    
    def save_image_from_array(self, img_array, predicted_class, confidence, min_confidence=0.7):
        """
        Save image from numpy array to database
        
        Args:
            img_array: numpy array (RGB format)
            predicted_class: Predicted disease class
            confidence: Prediction confidence
            min_confidence: Minimum confidence to save
        
        Returns:
            dict: Result with success status and file path
        """
        try:
            # Convert numpy array to PIL Image
            if isinstance(img_array, np.ndarray):
                # Ensure it's RGB
                if len(img_array.shape) == 3:
                    image = Image.fromarray(img_array.astype(np.uint8))
                else:
                    return {
                        'success': False,
                        'message': 'Invalid image array format',
                        'path': None
                    }
            else:
                image = img_array
            
            return self.save_image_to_database(image, predicted_class, confidence, min_confidence)
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error converting array to image: {str(e)}',
                'path': None
            }
    
    def get_image_count(self, predicted_class):
        """Get count of images in a disease directory"""
        disease_dir = os.path.join(self.base_dir, predicted_class)
        if os.path.exists(disease_dir):
            image_files = [f for f in os.listdir(disease_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
            return len(image_files)
        return 0
    
    def calculate_image_hash(self, image):
        """
        Calculate perceptual hash of image for duplicate detection
        
        Args:
            image: PIL Image object
        
        Returns:
            str: Algorithm-prefixed image hash (e.g. 'phash:...', 'md5:...')
        """
        try:
            if IMAGEHASH_AVAILABLE:
                # Use perceptual hash (pHash) for better duplicate detection
                # This detects similar images even with slight variations
                img_hash = phash(image, hash_size=16)
                return f"phash:{img_hash}"
            else:
                # Fallback: use MD5 hash of image bytes
                img_bytes = image.convert('RGB').tobytes()
                return f"md5:{hashlib.md5(img_bytes).hexdigest()}"
        except Exception:
            # Fallback to average hash if pHash fails
            if IMAGEHASH_AVAILABLE:
                try:
                    img_hash = average_hash(image, hash_size=16)
                    return f"ahash:{img_hash}"
                except Exception:
                    pass
            # Final fallback: use pixel bytes hash
            img_bytes = image.convert('RGB').tobytes()
            return f"md5:{hashlib.md5(img_bytes).hexdigest()}"
    
    def check_duplicate_image(self, image, predicted_class, similarity_threshold=5):
        """
        Check if similar image already exists in the database
        
        Args:
            image: PIL Image object
            predicted_class: Disease class directory to check
            similarity_threshold: Maximum hash difference to consider duplicate (0-64)
        
        Returns:
            dict: {'is_duplicate': bool, 'existing_path': str or None, 'similarity': float}
        """
        try:
            disease_dir = os.path.join(self.base_dir, predicted_class)
            
            if not os.path.exists(disease_dir):
                return {'is_duplicate': False, 'existing_path': None, 'similarity': 0.0}
            
            # Calculate hash of new image
            new_image_hash = self.calculate_image_hash(image)
            
            # Check all existing images in the directory
            image_files = [f for f in os.listdir(disease_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
            
            for filename in image_files:
                existing_path = os.path.join(disease_dir, filename)
                try:
                    # Load existing image and close handle promptly (important on Windows)
                    with Image.open(existing_path) as existing_image:
                        existing_hash = self.calculate_image_hash(existing_image)
                    
                    # Compare hashes using explicit algorithm prefix
                    if isinstance(new_image_hash, str) and isinstance(existing_hash, str):
                        new_alg, _, new_val = new_image_hash.partition(':')
                        ext_alg, _, ext_val = existing_hash.partition(':')

                        if (
                            IMAGEHASH_AVAILABLE
                            and new_alg in ('phash', 'ahash')
                            and new_alg == ext_alg
                            and new_val
                            and ext_val
                        ):
                            try:
                                new_hash_obj = hex_to_hash(new_val)
                                existing_hash_obj = hex_to_hash(ext_val)
                                
                                if new_hash_obj is not None and existing_hash_obj is not None:
                                    # Calculate hamming distance (scale threshold from 64-bit baseline to actual hash size)
                                    hash_diff = new_hash_obj - existing_hash_obj
                                    hash_size_total = float(new_hash_obj.hash.size) if hasattr(new_hash_obj, 'hash') else 64.0
                                    effective_threshold = similarity_threshold * (hash_size_total / 64.0)
                                    
                                    if hash_diff <= effective_threshold:
                                        similarity = 1.0 - (hash_diff / hash_size_total)  # Normalize to 0-1
                                        return {
                                            'is_duplicate': True,
                                            'existing_path': existing_path,
                                            'similarity': similarity,
                                            'hash_difference': hash_diff
                                        }
                            except Exception:
                                # If hash comparison fails, fall through to exact match
                                pass
                        
                        # Exact match for MD5 hashes or if imagehash comparison failed
                        if new_image_hash == existing_hash:
                            return {
                                'is_duplicate': True,
                                'existing_path': existing_path,
                                'similarity': 1.0,
                                'hash_difference': 0
                            }
                            
                except Exception as e:
                    print(f"Error checking {existing_path}: {e}")
                    continue
            
            return {'is_duplicate': False, 'existing_path': None, 'similarity': 0.0}
            
        except Exception as e:
            print(f"Error in duplicate check: {e}")
            return {'is_duplicate': False, 'existing_path': None, 'similarity': 0.0}
    
    def replace_existing_image(self, existing_path, new_image):
        """
        Replace existing image with new one
        
        Args:
            existing_path: Path to existing image
            new_image: PIL Image object to save
        
        Returns:
            bool: Success status
        """
        try:
            # Convert to RGB if needed
            if new_image.mode != 'RGB':
                new_image = new_image.convert('RGB')
            
            # Save over existing file
            new_image.save(existing_path, 'JPEG', quality=95)
            print(f"Replaced existing image: {existing_path}")
            return True
            
        except Exception as e:
            print(f"Error replacing image: {e}")
            return False

