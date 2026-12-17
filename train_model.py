# pyright: reportMissingImports=false
"""
Fixed Training Script for Crop Disease Prediction Model
Uses PlantVillage dataset to train a deep learning model
This version ensures proper data loading and training
"""

import os
import numpy as np
import tensorflow as tf
import csv
from tensorflow import keras
from keras import layers, models, callbacks
from keras.preprocessing.image import ImageDataGenerator
from keras.applications import MobileNetV2, EfficientNetB0
from keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from keras.optimizers import Adam
from keras.metrics import TopKCategoricalAccuracy
import json
import sys
import argparse
import shutil
import time

# Configure TensorFlow to use less memory
# Limit GPU memory growth (if GPU available)
try:
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
except Exception:
    pass  # No GPU or already configured

# Limit CPU memory usage (set TRAIN_THREADS=0 to let TensorFlow use all CPU cores)
_train_threads = int(os.environ.get('TRAIN_THREADS', '0'))
if _train_threads > 0:
    tf.config.threading.set_inter_op_parallelism_threads(_train_threads)
    tf.config.threading.set_intra_op_parallelism_threads(_train_threads)
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Configuration
CONFIG = {
    'data_dir': os.environ.get('TRAIN_DATA_DIR', 'data/train'),
    # High-accuracy defaults (use 224x224 to preserve disease texture patterns)
    'image_size': (224, 224),
    'batch_size': 16,
    'epochs': int(os.environ.get('TRAIN_EPOCHS', '30')),
    'fine_tune_epochs': int(os.environ.get('TRAIN_FINE_TUNE_EPOCHS', '15')),
    'validation_split': 0.2,
    'learning_rate': float(os.environ.get('TRAIN_LR', '0.0003')),
    'fine_tune_learning_rate': float(os.environ.get('TRAIN_FINE_TUNE_LR', '0.00005')),
    'warmup_epochs': int(os.environ.get('TRAIN_WARMUP_EPOCHS', '3')),
    'fine_tune_at': 40,  # Unfreeze last N layers of backbone
    'model_save_path': 'models/trained_crop_disease_model.h5',
    'class_names_path': 'models/class_names.json',
    'history_path': 'models/training_history.json',
    'training_log_path': 'models/training_log.csv',
    'resume_if_available': os.environ.get('TRAIN_RESUME', '1').strip().lower() in ('1', 'true', 'yes')
}

# Class name mapping from PlantVillage to app.py format
CLASS_NAME_MAPPING = {
    'Apple___Apple_scab': 'Apple___Apple_scab',
    'Apple___Black_rot': 'Apple___Black_rot',
    'Apple___Cedar_apple_rust': 'Apple___Cedar_apple_rust',
    'Apple___healthy': 'Apple___healthy',
    'Blueberry___healthy': 'Blueberry___healthy',
    'Cherry_(including_sour)___healthy': 'Cherry___healthy',
    'Cherry_(including_sour)___Powdery_mildew': 'Cherry___Powdery_mildew',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Corn___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_': 'Corn___Common_rust',
    'Corn_(maize)___healthy': 'Corn___healthy',
    'Corn_(maize)___Northern_Leaf_Blight': 'Corn___Northern_Leaf_Blight',
    'Grape___Black_rot': 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)': 'Grape___Esca_(Black_Measles)',
    'Grape___healthy': 'Grape___healthy',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Orange___Haunglongbing_(Citrus_greening)': 'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot': 'Peach___Bacterial_spot',
    'Peach___healthy': 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot': 'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy': 'Pepper,_bell___healthy',
    'Potato___Early_blight': 'Potato___Early_blight',
    'Potato___healthy': 'Potato___healthy',
    'Potato___Late_blight': 'Potato___Late_blight',
    'Raspberry___healthy': 'Raspberry___healthy',
    'Soybean___healthy': 'Soybean___healthy',
    'Squash___Powdery_mildew': 'Squash___Powdery_mildew',
    'Strawberry___healthy': 'Strawberry___healthy',
    'Strawberry___Leaf_scorch': 'Strawberry___Leaf_scorch',
    'Tomato___Bacterial_spot': 'Tomato___Bacterial_spot',
    'Tomato___Early_blight': 'Tomato___Early_blight',
    'Tomato___Late_blight': 'Tomato___Late_blight',
    'Tomato___Leaf_Mold': 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot': 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot': 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus': 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy': 'Tomato___healthy'
}

def create_model(num_classes, input_shape=(224, 224, 3), use_mobilenet=False):
    """Create a transfer learning model using MobileNetV2 (lighter) or EfficientNetB0.
    
    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        use_mobilenet: If True, use MobileNetV2 (much lighter, less memory). 
                      If False, try EfficientNetB0 (better accuracy but needs more RAM).
    
    Note:
        MobileNetV2 is recommended for systems with limited RAM (<8GB).
        EfficientNetB0 is better but requires more memory.
    """
    if use_mobilenet:
        # Use MobileNetV2 - much lighter, uses less memory
        # Use alpha=0.5 for smallest model (50% width = ~25% memory)
        print("Using MobileNetV2 with alpha=0.5 (MINIMAL memory usage)...")
        try:
            base_model = MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights='imagenet',
                alpha=0.5  # Minimal width multiplier (0.5 = 50% width, ~25% memory)
            )
        except Exception:
            print("Falling back to MobileNetV2 without ImageNet weights.")
            base_model = MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights=None,
                alpha=0.5
            )
    else:
        # Try EfficientNetB0 (better but needs more RAM)
        print("Using EfficientNetB0 (requires more RAM)...")
        fallback_mobilenet = False
        try:
            base_model = EfficientNetB0(
                input_shape=input_shape,
                include_top=False,
                weights='imagenet'
            )
        except ValueError as e:
            # Typical error:
            # "Shape mismatch in layer stem_conv ... expects (3,3,1,32) got (3,3,3,32)"
            print("\nWarning while loading EfficientNetB0 with ImageNet weights:")
            print(f"  {e}")
            print("Falling back to MobileNetV2 with ImageNet weights for stable transfer learning.")
            fallback_mobilenet = True
            base_model = MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights='imagenet',
                alpha=1.0
            )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Build model - ultra-simplified for very low memory
    # Use minimal dense layers to reduce memory usage
    if use_mobilenet:
        # Ultra-simple head for MobileNetV2 (minimal memory)
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),  # Minimal dense layer
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation='softmax', name='predictions')
        ])
    else:
        # Original architecture for EfficientNet (add MobileNet rescaling if fallback triggered)
        head_layers = []
        if fallback_mobilenet:
            head_layers.append(layers.Rescaling(1.0 / 127.5, offset=-1.0, input_shape=input_shape))
        head_layers.extend([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax', name='predictions')
        ])
        model = models.Sequential(head_layers)
    
    return model

def prepare_data_generators(use_mobilenet=False):
    """Prepare data generators with augmentation"""
    
    # Normalize path for Windows
    data_dir = os.path.normpath(CONFIG['data_dir'])
    
    # Verify directory exists
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}\nAbsolute path: {os.path.abspath(data_dir)}")
    
    # Verify directory has subdirectories (classes)
    subdirs = [d for d in os.listdir(data_dir)
               if os.path.isdir(os.path.join(data_dir, d))]
    if len(subdirs) == 0:
        raise ValueError(f"No class directories found in {data_dir}")

    # Keep classes in CLASS_NAME_MAPPING or canonical <Crop>___<Condition> folders
    valid_classes = sorted([c for c in subdirs if (c in CLASS_NAME_MAPPING or '___' in c)])
    ignored_classes = sorted([c for c in subdirs if c not in CLASS_NAME_MAPPING])

    if len(valid_classes) == 0:
        raise ValueError(
            "No valid class directories matched CLASS_NAME_MAPPING. "
            f"Found classes: {subdirs[:10]}"
        )

    print(f"   Found {len(subdirs)} class directories in dataset")
    print(f"   Using {len(valid_classes)} mapped classes for training")
    if ignored_classes:
        print(f"   Ignoring {len(ignored_classes)} unmapped classes (sample): {ignored_classes[:5]}")
    
    # Count total images
    total_images = 0
    for subdir in valid_classes:
        subdir_path = os.path.join(data_dir, subdir)
        try:
            image_files = [f for f in os.listdir(subdir_path) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))]
            total_images += len(image_files)
        except Exception as e:
            print(f"   Warning: Could not read {subdir}: {e}")
    
    print(f"   Total images found: {total_images}")
    
    if total_images == 0:
        raise ValueError(f"No images found in dataset directory: {data_dir}")
    
    # IMPORTANT:
    # Pretrained backbones expect specific input scaling. Mismatch here can stall learning.
    if use_mobilenet:
        preprocess_fn = mobilenet_preprocess  # maps [0,255] -> [-1,1]
        rescale_value = None
        print("   Using MobileNetV2 preprocessing (preprocess_input)")
    else:
        # EfficientNetB0 in this TF/Keras setup includes built-in rescaling when using imagenet weights.
        preprocess_fn = None
        rescale_value = None
        print("   Using EfficientNetB0 default preprocessing (no external rescale)")

    # Data augmentation for training (includes lighting & color shift to bridge studio vs outdoor field photos)
    train_datagen = ImageDataGenerator(
        rescale=rescale_value,
        preprocessing_function=preprocess_fn,
        rotation_range=35,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.25,
        brightness_range=(0.72, 1.28),
        channel_shift_range=22.0,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest',
        validation_split=CONFIG['validation_split']
    )
    
    # Validation generator (only rescaling, no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=rescale_value,
        preprocessing_function=preprocess_fn,
        validation_split=CONFIG['validation_split']
    )
    
    print(f"   Creating training generator...")
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=CONFIG['image_size'],
        batch_size=CONFIG['batch_size'],
        class_mode='categorical',
        classes=valid_classes,
        subset='training',
        shuffle=True,
        seed=42
    )
    
    print(f"   Creating validation generator...")
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=CONFIG['image_size'],
        batch_size=CONFIG['batch_size'],
        class_mode='categorical',
        classes=valid_classes,
        subset='validation',
        shuffle=False,
        seed=42
    )
    
    # Verify generators loaded data
    if train_generator.samples == 0:
        raise ValueError("Training generator found 0 samples. Check dataset structure.")
    if val_generator.samples == 0:
        raise ValueError("Validation generator found 0 samples. Check dataset structure.")
    
    print(f"   Training samples: {train_generator.samples:,}")
    print(f"   Validation samples: {val_generator.samples:,}")
    print(f"   Classes: {train_generator.num_classes}")
    
    return train_generator, val_generator


def compute_class_weights(train_generator):
    """Compute class weights to reduce class imbalance impact."""
    class_counts = np.bincount(train_generator.classes)
    num_classes = len(class_counts)
    total_samples = np.sum(class_counts)

    class_weights = {}
    for class_idx, count in enumerate(class_counts):
        if count > 0:
            raw_w = float(total_samples / (num_classes * count))
            class_weights[class_idx] = float(max(0.4, min(2.8, raw_w)))
        else:
            class_weights[class_idx] = 1.0

    print("   Class weights computed for imbalance handling")
    return class_weights

def train_model():
    """Main training function"""
    
    print("=" * 60)
    print("Crop Disease Prediction Model Training")
    print("Using PlantVillage Dataset")
    print("=" * 60)
    
    # Check if dataset exists
    data_dir_abs = os.path.abspath(CONFIG['data_dir'])
    if not os.path.exists(CONFIG['data_dir']):
        raise FileNotFoundError(f"Dataset directory not found: {CONFIG['data_dir']}\nAbsolute path: {data_dir_abs}")
    
    print(f"\n1. Loading dataset from: {CONFIG['data_dir']}")
    print(f"   Absolute path: {data_dir_abs}")
    
    # Prepare data generators
    print("   Initializing data generators...")
    try:
        use_mobilenet = CONFIG['batch_size'] <= 4 or CONFIG['image_size'][0] < 224
        train_generator, val_generator = prepare_data_generators(use_mobilenet=use_mobilenet)
    except Exception as e:
        print(f"\nERROR: Failed to prepare data generators: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # Get class names (these are the directory names from PlantVillage dataset)
    dataset_class_names = sorted(train_generator.class_indices.keys())
    num_classes = len(dataset_class_names)
    
    print(f"\n2. Found {num_classes} classes in dataset")
    print(f"   Sample classes: {', '.join(dataset_class_names[:5])}...")
    
    # Create mapping from dataset class names to app.py class names
    class_index_to_app_name = {}
    dataset_to_app_mapping = {}
    
    for dataset_class_name in dataset_class_names:
        if dataset_class_name in CLASS_NAME_MAPPING:
            app_class_name = CLASS_NAME_MAPPING[dataset_class_name]
        else:
            app_class_name = dataset_class_name  # Use as-is if no match
    
        dataset_to_app_mapping[dataset_class_name] = app_class_name
        
        # Map class index to app class name
        class_idx = train_generator.class_indices[dataset_class_name]
        class_index_to_app_name[class_idx] = app_class_name
    
    # Create list of app class names in the same order as dataset classes
    mapped_class_names = [dataset_to_app_mapping[name] for name in dataset_class_names]
    
    print(f"   Mapped to {len(set(mapped_class_names))} unique app classes")
    
    print(f"\n3. Loading or creating model...")
    optimizer = Adam(
        learning_rate=CONFIG['learning_rate'],
        clipnorm=1.0  # Clip gradients to prevent explosion
    )

    # Resume support: load checkpoint before creating a new backbone from scratch.
    initial_epoch_stage1 = 0
    best_known_val_acc = 0.0
    loaded_from_checkpoint = False
    model = None
    if os.path.exists(CONFIG['training_log_path']):
        try:
            with open(CONFIG['training_log_path'], newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    val_acc_str = (row.get('val_accuracy') or '').strip()
                    if val_acc_str != '':
                        try:
                            best_known_val_acc = max(best_known_val_acc, float(val_acc_str))
                        except ValueError:
                            continue
        except Exception:
            pass

    skip_stage1 = bool(CONFIG.get('fine_tune_only', False))
    expanded_from_checkpoint = False
    if (CONFIG['resume_if_available'] or skip_stage1) and os.path.exists(CONFIG['model_save_path']):
        try:
            last_epoch = -1
            if os.path.exists(CONFIG['training_log_path']):
                with open(CONFIG['training_log_path'], newline='', encoding='utf-8') as f:
                    for row in csv.DictReader(f):
                        epoch_str = (row.get('epoch') or '').strip()
                        val_acc_str = (row.get('val_accuracy') or '').strip()
                        if epoch_str != '' and val_acc_str != '':
                            try:
                                last_epoch = max(last_epoch, int(float(epoch_str)))
                            except ValueError:
                                continue

            old_model = tf.keras.models.load_model(
                CONFIG['model_save_path'],
                custom_objects={'TopKCategoricalAccuracy': TopKCategoricalAccuracy}
            )
            old_num_classes = int(old_model.output_shape[-1])

            if old_num_classes != num_classes:
                # Expand existing trained backbone & dense head to support new crop/disease classes.
                pre_expand_backup = CONFIG['model_save_path'].replace('.h5', '.pre_expand.h5')
                if not os.path.exists(pre_expand_backup):
                    shutil.copy2(CONFIG['model_save_path'], pre_expand_backup)
                    print(f"   Saved pre-expansion checkpoint backup: {pre_expand_backup}")

                old_class_names = []
                if os.path.exists(CONFIG['class_names_path']):
                    with open(CONFIG['class_names_path'], 'r', encoding='utf-8') as cf:
                        old_info = json.load(cf) or {}
                        old_class_names = old_info.get('dataset_class_names') or []

                print(f"   Expanding trained {old_num_classes}-class model -> {num_classes} classes (transferring learned backbone & matching head weights)...")
                base_backbone = next((l for l in old_model.layers if hasattr(l, 'layers') and len(l.layers) > 0), old_model.layers[0])
                base_backbone.trainable = False

                new_head = layers.Dense(num_classes, activation='softmax', name='predictions')
                model = models.Sequential(old_model.layers[:-1] + [new_head])
                model(tf.zeros((1, *CONFIG['image_size'], 3), dtype=tf.float32))

                old_w, old_b = old_model.layers[-1].get_weights()
                new_w, new_b = new_head.get_weights()
                old_idx_map = {name: i for i, name in enumerate(old_class_names)}
                transferred = 0
                for new_idx, ds_name in enumerate(dataset_class_names):
                    old_idx = old_idx_map.get(ds_name)
                    if old_idx is not None and old_idx < old_w.shape[1]:
                        new_w[:, new_idx] = old_w[:, old_idx]
                        new_b[new_idx] = old_b[old_idx]
                        transferred += 1
                new_head.set_weights([new_w, new_b])
                print(f"   Transferred classifier weights for {transferred}/{old_num_classes} existing classes.")

                model.compile(
                    optimizer=optimizer,
                    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                    metrics=['accuracy', TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
                )
                loaded_from_checkpoint = True
                expanded_from_checkpoint = True
                best_known_val_acc = 0.0
                initial_epoch_stage1 = 0
                skip_stage1 = False
            elif skip_stage1 or (last_epoch >= 0 and last_epoch < CONFIG['epochs']):
                backup_path = CONFIG['model_save_path'].replace('.h5', '.backup.h5')
                if not os.path.exists(backup_path):
                    shutil.copy2(CONFIG['model_save_path'], backup_path)
                    print(f"   Created safety backup: {backup_path}")
                print(f"   Loading existing checkpoint: {CONFIG['model_save_path']} (best val_acc={best_known_val_acc:.4f})")
                model = old_model
                model.compile(
                    optimizer=optimizer,
                    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                    metrics=['accuracy', TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
                )
                loaded_from_checkpoint = True
                if not skip_stage1 and last_epoch >= 0:
                    initial_epoch_stage1 = last_epoch + 1
                print("Found trained checkpoint. Ready for continued training / fine-tuning.")
        except Exception as e:
            print(f"   Resume skipped due to parse/load issue: {e}")

    if not loaded_from_checkpoint:
        # Use MobileNetV2 only when memory-constrained.
        model = create_model(num_classes, input_shape=(*CONFIG['image_size'], 3), use_mobilenet=use_mobilenet)
        model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=['accuracy', TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        )
    
    print(f"   Model created with {model.count_params():,} parameters")
    
    # Create model directory
    os.makedirs('models', exist_ok=True)
    
    # Build callbacks per stage so logger behavior is correct.
    def build_callbacks(csv_append=False, include_warmup=False, initial_best=None):
        ckpt = callbacks.ModelCheckpoint(
            CONFIG['model_save_path'],
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1,
            save_weights_only=False
        )
        if initial_best is not None and initial_best > 0:
            ckpt.best = float(initial_best)
        cbs = [
            ckpt,
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.CSVLogger(CONFIG['training_log_path'], append=csv_append)
        ]

        if include_warmup and CONFIG['warmup_epochs'] > 0:
            base_lr = CONFIG['learning_rate']
            warmup_epochs = CONFIG['warmup_epochs']

            def warmup_schedule(epoch, lr):
                if epoch < warmup_epochs:
                    # Linear warmup from 20% base LR -> 100% base LR
                    return base_lr * (0.2 + 0.8 * ((epoch + 1) / warmup_epochs))
                return lr

            cbs.insert(0, callbacks.LearningRateScheduler(warmup_schedule, verbose=1))

        return cbs
    
    # Calculate steps with ceil to include all samples each epoch
    steps_per_epoch = int(np.ceil(train_generator.samples / CONFIG['batch_size']))
    validation_steps = int(np.ceil(val_generator.samples / CONFIG['batch_size']))
    class_weights = compute_class_weights(train_generator)
    
    print(f"\n4. Training configuration:")
    print(f"   Steps per epoch: {steps_per_epoch}")
    print(f"   Validation steps: {validation_steps}")
    print(f"   Epochs: {CONFIG['epochs']} (fine_tune_only={skip_stage1})")
    print(f"   Fine-tune epochs: {CONFIG['fine_tune_epochs']} (unfreeze top {CONFIG['fine_tune_at']} layers)")
    print(f"   Batch size: {CONFIG['batch_size']}")
    print(f"   LR: {CONFIG['learning_rate']}")
    print(f"   Fine-tune LR: {CONFIG['fine_tune_learning_rate']}")
    print(f"   Warmup epochs: {CONFIG['warmup_epochs']}")
    
    # Train model
    print(f"\n5. Starting training...")
    print("=" * 60)
    
    # Add validation data sanity check
    print(f"\n   Validation samples: {val_generator.samples:,}")
    print(f"   Validation classes: {val_generator.num_classes}")
    
    history_stage1 = None
    best_stage1_val = 0.0 if skip_stage1 else (best_known_val_acc if loaded_from_checkpoint else 0.0)
    if not skip_stage1 and initial_epoch_stage1 < CONFIG['epochs']:
        # Stage 1: train classifier head with frozen backbone
        print("\n   Stage 1/2: Training classification head (frozen backbone)")
        history_stage1 = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            initial_epoch=initial_epoch_stage1,
            epochs=CONFIG['epochs'],
            validation_data=val_generator,
            validation_steps=validation_steps,
            callbacks=build_callbacks(
                csv_append=initial_epoch_stage1 > 0,
                include_warmup=(initial_epoch_stage1 == 0),
                initial_best=best_stage1_val
            ),
            verbose=1,
            class_weight=class_weights
        )
        best_stage1_val = max([best_stage1_val] + (history_stage1.history.get('val_accuracy', []) or []))
    else:
        print("\n   Stage 1/2 skipped (proceeding directly to fine-tuning from checkpoint)")

    # Stage 2: fine-tune upper layers for better feature adaptation
    print("\n   Stage 2/2: Fine-tuning top backbone layers")
    base_model = next((l for l in model.layers if hasattr(l, 'layers') and len(l.layers) > 0), model.layers[0])
    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - CONFIG['fine_tune_at'])
    for i, layer in enumerate(base_model.layers):
        if i < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=CONFIG['fine_tune_learning_rate'], clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy', TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
    )

    history_stage2 = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=CONFIG['fine_tune_epochs'],
        validation_data=val_generator,
        validation_steps=validation_steps,
        callbacks=build_callbacks(csv_append=True, initial_best=best_stage1_val),
        verbose=1,
        class_weight=class_weights
    )

    # Merge both training histories for saving
    if history_stage1 is not None:
        history = history_stage1
        for metric_name, values in history_stage2.history.items():
            history.history.setdefault(metric_name, [])
            history.history[metric_name].extend(values)
    else:
        history = history_stage2
    
    print("\n6. Training completed!")
    
    # Evaluate model
    print("\n7. Evaluating model...")
    eval_results = model.evaluate(val_generator, verbose=1)
    val_accuracy = eval_results[1]
    val_top3 = eval_results[2] if len(eval_results) > 2 else 0.0
    print(f"   Validation Accuracy: {val_accuracy:.4f}")
    print(f"   Validation Top-3 Accuracy: {val_top3:.4f}")
    
    # Save model
    print("\n8. Saving model...")
    model.save(CONFIG['model_save_path'])
    print(f"    Model saved to: {CONFIG['model_save_path']}")
    
    # Save class names and mappings
    class_info = {
        'dataset_class_names': dataset_class_names,
        'app_class_names': mapped_class_names,
        'class_mapping': dataset_to_app_mapping,
        'class_index_mapping': class_index_to_app_name,
        'class_indices': train_generator.class_indices
    }
    with open(CONFIG['class_names_path'], 'w') as f:
        json.dump(class_info, f, indent=2)
    print(f"    Class names and mappings saved to: {CONFIG['class_names_path']}")
    
    # Save training history
    history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
    with open(CONFIG['history_path'], 'w') as f:
        json.dump(history_dict, f, indent=2)
    print(f"    Training history saved to: {CONFIG['history_path']}")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print(f"Final validation accuracy: {val_accuracy:.4f}")
    print("=" * 60)
    
    return model, mapped_class_names, history

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train or fine-tune the Crop Disease Prediction CNN.')
    parser.add_argument('--data-dir', default=CONFIG['data_dir'], help='Training dataset directory (default: data/train)')
    parser.add_argument('--epochs', type=int, default=CONFIG['epochs'], help='Total Stage 1 epochs (frozen backbone)')
    parser.add_argument('--fine-tune-epochs', type=int, default=CONFIG['fine_tune_epochs'], help='Stage 2 fine-tuning epochs (unfrozen top layers)')
    parser.add_argument('--fine-tune-at', type=int, default=CONFIG['fine_tune_at'], help='Number of top backbone layers to unfreeze in Stage 2')
    parser.add_argument('--fine-tune-only', action='store_true', help='Skip Stage 1 and directly fine-tune the existing saved model checkpoint')
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'], help='Training batch size (default: 16)')
    parser.add_argument('--lr', type=float, default=CONFIG['learning_rate'], help='Stage 1 learning rate')
    parser.add_argument('--fine-tune-lr', type=float, default=CONFIG['fine_tune_learning_rate'], help='Stage 2 fine-tuning learning rate')
    parser.add_argument('--no-resume', action='store_true', help='Start fresh instead of resuming from models/trained_crop_disease_model.h5')
    args = parser.parse_args()

    CONFIG['data_dir'] = args.data_dir
    CONFIG['epochs'] = args.epochs
    CONFIG['fine_tune_epochs'] = args.fine_tune_epochs
    CONFIG['fine_tune_at'] = args.fine_tune_at
    CONFIG['fine_tune_only'] = args.fine_tune_only
    CONFIG['batch_size'] = args.batch_size
    CONFIG['learning_rate'] = args.lr
    CONFIG['fine_tune_learning_rate'] = args.fine_tune_lr
    if args.no_resume:
        CONFIG['resume_if_available'] = False

    try:
        model, class_names, history = train_model()
        print(f"\nModel is ready for predictions!")
        print("Note: To use the new model, ensure it's loaded in app.py")
        print("      or restart the application server.")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
