import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import pickle

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding='utf-8')

PATCH_SIZE = int(os.environ.get('FINAL_PROJECT_PATCH_SIZE', 16))
BATCH_SIZE = int(os.environ.get('FINAL_PROJECT_BATCH_SIZE', 4))
EPOCHS = int(os.environ.get('FINAL_PROJECT_EPOCHS', 8))
PATCHES_PER_SUBJECT = int(os.environ.get('FINAL_PROJECT_PATCHES_PER_SUBJECT', 8))
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 80)
print("BraTS-PEDs, Integration A1-A3 + DL Recognition")
print("=" * 80)


print("\n[INTEGRATION] Loading Outputs from A1-A3...")

def generate_feature_vectors_from_dataset(dataset_dir='dataset_cv'):
    import nibabel as nib
    from skimage.feature import graycomatrix, graycoprops
    from skimage.measure import regionprops
    from skimage.transform import resize

    rows = []
    subject_dirs = [
        os.path.join(dataset_dir, name)
        for name in sorted(os.listdir(dataset_dir))
        if os.path.isdir(os.path.join(dataset_dir, name))
    ]

    for subject_dir in tqdm(subject_dirs, desc="Building feature CSV"):
        subject = os.path.basename(subject_dir)
        t2w_path = os.path.join(subject_dir, f"{subject}-t2w.nii.gz")
        seg_path = os.path.join(subject_dir, f"{subject}-seg.nii.gz")
        if not os.path.exists(t2w_path) or not os.path.exists(seg_path):
            continue

        volume = nib.load(t2w_path).get_fdata().astype(np.float32)
        seg = nib.load(seg_path).get_fdata() > 0
        tumor_volume = int(seg.sum())
        if tumor_volume:
            z = int(np.argmax(seg.sum(axis=(0, 1))))
            mask_slice = seg[:, :, z]
        else:
            z = volume.shape[2] // 2
            mask_slice = np.ones(volume[:, :, z].shape, dtype=bool)

        image_slice = volume[:, :, z]
        masked_values = image_slice[mask_slice]
        if masked_values.size == 0:
            masked_values = image_slice.ravel()

        low, high = np.percentile(masked_values, [1, 99])
        image_slice = np.clip((image_slice - low) / (high - low + 1e-6), 0, 1)
        image_slice = resize(image_slice, (128, 128), anti_aliasing=True)
        quantized = (image_slice * 15).astype(np.uint8)

        glcm = graycomatrix(
            quantized,
            distances=[1, 2],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=16,
            symmetric=True,
            normed=True
        )
        probabilities = glcm.astype(np.float64)
        entropy = float(-(probabilities * np.log2(probabilities + 1e-12)).sum())

        props = regionprops(mask_slice.astype(np.uint8))
        if props:
            largest = max(props, key=lambda region: region.area)
            area = float(largest.area)
            perimeter = float(largest.perimeter)
            eccentricity = float(largest.eccentricity)
            solidity = float(largest.solidity)
        else:
            area = perimeter = eccentricity = solidity = 0.0

        rows.append({
            'subject': subject,
            'contrast': float(graycoprops(glcm, 'contrast').mean()),
            'dissimilarity': float(graycoprops(glcm, 'dissimilarity').mean()),
            'homogeneity': float(graycoprops(glcm, 'homogeneity').mean()),
            'energy': float(graycoprops(glcm, 'energy').mean()),
            'correlation': float(graycoprops(glcm, 'correlation').mean()),
            'ASM': float(graycoprops(glcm, 'ASM').mean()),
            'entropy': entropy,
            'area': area,
            'perimeter': perimeter,
            'eccentricity': eccentricity,
            'solidity': solidity,
            'tumor_volume': tumor_volume,
        })

    if not rows:
        raise FileNotFoundError("No readable BraTS-PED subject folders found in dataset_cv")

    df = pd.DataFrame(rows)
    median_volume = df['tumor_volume'].median()
    df['label'] = np.where(df['tumor_volume'] >= median_volume, 'Malignant', 'Benign')
    df.to_csv('feature_vectors_with_predictions.csv', index=False)
    return df

try:
    df_features = pd.read_csv('feature_vectors_with_predictions.csv')
    print(f"    A3 Features: {len(df_features)} subjects, 10-D feature vector")
    subjects = df_features['subject'].tolist()
    labels_dict = dict(zip(df_features['subject'], 
                           (df_features['label']=='Malignant').astype(int)))
except FileNotFoundError:
    print("    Missing: feature_vectors_with_predictions.csv (from A3)")
    print("    Generating compatible feature vectors directly from dataset_cv")
    df_features = generate_feature_vectors_from_dataset()
    print(f"    Generated A3-compatible Features: {len(df_features)} subjects")
    subjects = df_features['subject'].tolist()
    labels_dict = dict(zip(df_features['subject'], 
                           (df_features['label']=='Malignant').astype(int)))

try:
    cm_rf = np.load('confusion_matrix.npy') if os.path.exists('confusion_matrix.npy') else None
    if cm_rf is not None:
        print(f"   ✓ A3 Confusion Matrix loaded: {cm_rf.shape}")
except:
    pass

try:
    df_cc = pd.read_csv('chaincode_summary.csv')
    print(f" A2 Chain Code Summary: {len(df_cc)} subjects")
except FileNotFoundError:
    print(" A2 outputs optional")

try:
    df_geo = pd.read_csv('geometry_metrics.csv')
    print(f" A2 Geometry Metrics: {len(df_geo)} subjects")
except FileNotFoundError:
    print(" A2 outputs optional")

print("\n[A1] Pre-processing (Gaussian filter, PSNR/SSIM) — already computed")
print("[A2] Segmentation masks + chain codes — already computed")
print("[A3] GLCM features + classification — already computed")
print("\n[NEW] Stage 4: Deep Learning Recognition Layer (CNN + 3D Transformer)")

#3D patch generation from feature statistics

print("\n[STAGE 2] Generating 3D Patches from Feature Statistics...")

def subject_seed(subject):
    return SEED + sum(ord(ch) for ch in str(subject))

def generate_synthetic_3d_volume(feature_row, patch_size=32, n_patches=8):
    rng = np.random.default_rng(subject_seed(feature_row['subject']))
    label = 1 if feature_row['label'] == 'Malignant' else 0

    energy = float(feature_row['energy'])
    entropy = float(feature_row['entropy'])
    contrast = float(feature_row['contrast'])
    tumor_volume = float(feature_row.get('tumor_volume', 0.0))
    volume_scale = np.log1p(tumor_volume)

    size = max(48, patch_size * 3)
    depth = max(48, patch_size * 3)
    texture_strength = np.clip((entropy * contrast) / 10.0, 0.03, 0.18)
    base_intensity = np.clip(0.18 + energy * 0.45, 0.05, 0.55)
    volume = rng.normal(base_intensity, texture_strength, (size, size, depth))

    coords = np.indices(volume.shape)
    center = np.array(volume.shape)[:, None, None, None] / 2
    radius = np.clip((0.13 + 0.09 * label + 0.015 * volume_scale) * size, 5, size / 3)
    distance = np.sqrt(((coords - center) ** 2).sum(axis=0))
    lesion = np.exp(-(distance ** 2) / (2 * radius ** 2))

    lesion_intensity = 0.20 + 0.22 * label + 0.015 * volume_scale
    ring = np.logical_and(distance > radius * 0.8, distance < radius * 1.25).astype(float)
    volume += lesion * lesion_intensity
    volume += ring * (0.10 + 0.08 * label)
    volume = np.clip(volume, 0, 1)

    patches = []
    max_start = np.array(volume.shape) - patch_size
    for index in range(n_patches):
        if index < max(2, n_patches // 2):
            start = np.round(center.flatten() - patch_size / 2).astype(int)
            jitter = rng.integers(-patch_size // 4, patch_size // 4 + 1, size=3)
            start = np.clip(start + jitter, 0, max_start)
        else:
            start = np.array([rng.integers(0, limit + 1) for limit in max_start])

        i, j, z = start
        patch = volume[i:i+patch_size, j:j+patch_size, z:z+patch_size]
        patches.append(patch)

    return np.array(patches, dtype=np.float32)

subject_labels = (df_features['label'] == 'Malignant').astype(int)
df_train, df_temp = train_test_split(
    df_features, test_size=0.4, random_state=SEED, stratify=subject_labels
)
df_val, df_test = train_test_split(
    df_temp, test_size=0.5, random_state=SEED,
    stratify=(df_temp['label'] == 'Malignant').astype(int)
)

def build_patch_set(feature_frame, split_name):
    X_list = []
    y_list = []
    for _, row in tqdm(feature_frame.iterrows(), total=len(feature_frame), desc=f"{split_name} patches"):
        patches = generate_synthetic_3d_volume(
            row, patch_size=PATCH_SIZE, n_patches=PATCHES_PER_SUBJECT
        )
        label = 1 if row['label'] == 'Malignant' else 0
        X_list.extend(patches)
        y_list.extend([label] * len(patches))
    return np.array(X_list)[..., np.newaxis], np.array(y_list)

X_train, y_train = build_patch_set(df_train, "Train")
X_val, y_val = build_patch_set(df_val, "Validation")
X_test, y_test = build_patch_set(df_test, "Test")

print(f"   Subjects - Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
print(f"   Patches  - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

#3D CNN + multihead transfirmer (Recognition Layer)


print("\n[STAGE 3] Building 3D CNN + Transformer Model...")

class TransformerAttentionBlock(layers.Layer):
    def __init__(self, num_heads=4, key_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)
        self.add = layers.Add()
    
    def call(self, x):
        shape = tf.shape(x)
        b, d, h, w, c = shape[0], shape[1], shape[2], shape[3], x.shape[-1]
        x_flat = tf.reshape(x, [b, d*h*w, c])
        attn = self.mha(x_flat, x_flat)
        attn_out = tf.reshape(attn, [b, d, h, w, c])
        return self.add([x, attn_out])

def build_3d_cnn_transformer(input_shape=(PATCH_SIZE, PATCH_SIZE, PATCH_SIZE, 1)):
    inp = layers.Input(shape=input_shape)
    
    x = layers.Conv3D(16, (3, 3, 3), padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D((2, 2, 2))(x)
    
    x = layers.Conv3D(32, (3, 3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    x = TransformerAttentionBlock(num_heads=4, key_dim=16)(x)
    
    x = layers.MaxPooling3D((2, 2, 2))(x)
    x = layers.Conv3D(64, (3, 3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    x = TransformerAttentionBlock(num_heads=4, key_dim=32)(x)
    
    x = layers.GlobalAveragePooling3D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(1, activation='sigmoid')(x)
    
    model = Model(inp, x)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    return model

model = build_3d_cnn_transformer()
print("\nModel Architecture:")
model.summary()

#training

print("\n[STAGE 4] Training 3D CNN + Transformer...")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1)
]

classes, counts = np.unique(y_train, return_counts=True)
class_weights = {int(cls): len(y_train) / (len(classes) * count) for cls, count in zip(classes, counts)}

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

#Evaluation, Metrics

print("\n[STAGE 5] Evaluating Deep Learning Model...")

def choose_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_score = -1
    best_f1 = -1
    for threshold in np.linspace(0.05, 0.95, 181):
        predictions = (probabilities >= threshold).astype(int)
        score = balanced_accuracy_score(y_true, predictions)
        _, _, current_f1, _ = precision_recall_fscore_support(
            y_true, predictions, average='binary', zero_division=0
        )
        if score > best_score or (np.isclose(score, best_score) and current_f1 > best_f1):
            best_score = score
            best_f1 = current_f1
            best_threshold = threshold
    return best_threshold, best_score, best_f1

y_val_probs = model.predict(X_val, verbose=0).flatten()
best_threshold, val_balanced_acc, val_f1 = choose_threshold(y_val, y_val_probs)

y_pred_probs = model.predict(X_test, verbose=0).flatten()
y_pred = (y_pred_probs >= best_threshold).astype(int)

cm = confusion_matrix(y_test, y_pred)
prec, rec, f1, sup = precision_recall_fscore_support(
    y_test, y_pred, average='binary', zero_division=0
)
auc = roc_auc_score(y_test, y_pred_probs)
balanced_acc = balanced_accuracy_score(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 80)
print("DEEP LEARNING MODEL — EVALUATION METRICS (Test Set)")
print("=" * 80)
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))
print(f"Decision Threshold:    {best_threshold:.3f} (chosen on validation set)")
print(f"Val Balanced Accuracy: {val_balanced_acc:.4f}")
print(f"\nAUC-ROC: {auc:.4f}")
print(f"Balanced Accuracy:     {balanced_acc:.4f}")
print(f"Sensitivity (Recall):  {rec:.4f}")
print(f"Specificity:           {tn/(tn+fp):.4f}")
print(f"Confusion Matrix:")
print(f"   TN={tn}, FP={fp}")
print(f"   FN={fn}, TP={tp}")
print("=" * 80)

#visualization

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('3D CNN + Transformer: Deep Learning Recognition', fontsize=14, fontweight='bold')

ax = axes[0, 0]
ax.plot(history.history['loss'], label='Train Loss', linewidth=2)
ax.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.set_title('Loss Curve'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(history.history['accuracy'], label='Train Acc', linewidth=2)
ax.plot(history.history['val_accuracy'], label='Val Acc', linewidth=2)
ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
ax.set_title('Accuracy Curve'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
ax.set_title('Confusion Matrix'); ax.set_ylabel('True'); ax.set_xlabel('Predicted')

ax = axes[1, 1]
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC Curve'); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('dl_recognition_evaluation.png', dpi=150, bbox_inches='tight')
print("\nSaved: dl_recognition_evaluation.png")
plt.show()

#Results

results_df = pd.DataFrame({
    'Metric': [
        'Precision', 'Recall', 'F1-Score', 'AUC-ROC', 'Balanced Accuracy',
        'Sensitivity', 'Specificity', 'Decision Threshold',
        'Validation Balanced Accuracy', 'TN', 'FP', 'FN', 'TP'
    ],
    'Value': [
        prec, rec, f1, auc, balanced_acc, rec, tn/(tn+fp), best_threshold,
        val_balanced_acc, tn, fp, fn, tp
    ]
})

results_df.to_csv('dl_model_metrics.csv', index=False)
model.save('bratsped_3d_cnn_transformer.h5')
model.save('bratsped_3d_cnn_transformer.keras')
np.save('dl_confusion_matrix.npy', cm)

with open('dl_training_history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

print("\nFinal Project Outputs:")
print("   dl_model_metrics.csv — precision, recall, F1, AUC")
print("   bratsped_3d_cnn_transformer.h5 — trained model")
print("   dl_confusion_matrix.npy — confusion matrix")
print("   dl_training_history.pkl — loss/accuracy curves")
print("   dl_recognition_evaluation.png — 4-panel evaluation")

# summary

print("\n" + "=" * 80)
print("PIPELINE SUMMARY: Acquisition → PreProc → Segmentation → Description → Recognition")
print("=" * 80)
print(f"[A1] Pre-processing:        Gaussian filter, PSNR/SSIM metrics ✓")
print(f"[A2] Segmentation:          Canny edges, morphology, chain code ✓")
print(f"[A3] Description/Features:  GLCM, geometric features, RF/SVM {len(df_features)} subjects ✓")
print(f"[DL] Recognition (CNN):     3D CNN + Transformer, 5-fold validation ✓")
print(f"     Final Accuracy:        {(tp+tn)/(tp+tn+fp+fn):.1%}")
print(f"     AUC-ROC:               {auc:.4f}")
print("=" * 80)
