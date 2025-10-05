import numpy as np
import os
import zipfile
import glob 
import warnings
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)

ZIP_FILE_PATH = 'C:\\Users\\MOKSHA\\OneDrive\\Desktop\\SCT\\archive (3).zip'

EXTRACT_DIR = './extracted_data' 
IMAGE_SIZE = 50 
PIXEL_COUNT = IMAGE_SIZE * IMAGE_SIZE

SHOULD_EXTRACT = True 

def extract_zip(zip_path, extract_to):
    """Handles the unzipping of the dataset archive."""
    print(f"Attempting to extract {zip_path}...")
    try:
        os.makedirs(extract_to, exist_ok=True) 
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
           
            zip_ref.extractall(extract_to)
        print(f"Successfully extracted data to {extract_to}")
    except FileNotFoundError:
        print(f"ERROR: Zip file not found at {zip_path}. Please check the path.")
    except Exception as e:
        print(f"An error occurred during extraction: {e}")

def find_image_root(base_dir):
    """
    Dynamically finds the actual root directory containing 'Cat' and 'Dog' folders.
    This handles common issues where extraction creates an extra wrapping folder.
    """
   
    if not os.path.exists(base_dir):
        print(f"Error: Extraction directory '{base_dir}' not found. Please ensure 'SHOULD_EXTRACT' is set to True.")
        return None
        

    expected_path = os.path.join(base_dir, 'PetImages')
    if os.path.exists(expected_path):
        return expected_path
    
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    if len(subdirs) == 1:
        nested_path = os.path.join(base_dir, subdirs[0], 'PetImages')
        if os.path.exists(nested_path):
            print(f"Path adjustment: Found nested root '{subdirs[0]}'.")
            return nested_path
        
    print("Error: Could not find 'PetImages' folder in the expected structure.")
    return None


def preview_sample_images(base_dir, categories, num_samples=5):
    """
    Loads and displays a few sample images using Matplotlib for visualization.
    """
    image_root = find_image_root(base_dir)
    if image_root is None:
        return

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    print("\n--- Previewing Sample Images ---")
    
    image_count = 0
    
    search_path = os.path.join(image_root, '**', '*.jpg')
    image_files = glob.glob(search_path, recursive=True)
    
    if not image_files:
        print("No images found for preview.")
        return

    np.random.shuffle(image_files)
    
    for i in range(min(num_samples, len(image_files))):
        img_path = image_files[i]
        
        label = "Unknown"
        if "Cat" in img_path:
            label = "Cat"
        elif "Dog" in img_path:
            label = "Dog"
            
        try:
            img = Image.open(img_path)
            
            ax = axes[i]
            ax.imshow(img)
            ax.set_title(f"Label: {label}")
            ax.axis('off')
            image_count += 1
        except Exception:
            continue

    if image_count > 0:
        plt.tight_layout()
        plt.show()
    else:
        print("Could not load any sample images for preview.")


def preprocess_and_load_images(base_dir, img_size):
    """
    Loads images, converts them to grayscale, resizes, and flattens them
    into feature vectors suitable for SVM.
    """
    image_root = find_image_root(base_dir)
    if image_root is None:
        return np.array([]), np.array([])
        
    features = []
    labels = []
    categories = ['Cat', 'Dog']
    
    print("\n--- Starting Feature Extraction ---")
    total_images_loaded = 0

    for label_id, category in enumerate(categories):
        path = os.path.join(image_root, category)
        
        if not os.path.exists(path):
            print(f"Warning: Category folder not found: {path}. Skipping.")
            continue
            
        image_files = glob.glob(os.path.join(path, '*.jpg'))
        
        for i, img_path in enumerate(image_files):
            try:
                img = Image.open(img_path).convert('L') 
                img = img.resize((img_size, img_size))
                
                data = np.asarray(img).flatten()
                
                features.append(data / 255.0)
                labels.append(label_id)
                total_images_loaded += 1
                
            except Exception:
                continue
            
            if total_images_loaded % 5000 == 0 and total_images_loaded > 0:
                print(f"Processed {total_images_loaded} images...")

    if len(features) > 0:
        print(f"Successfully loaded {len(features)} total images.")
        return np.array(features), np.array(labels)
    else:
        print("No images found in the expected directory structure.")
        return np.array([]), np.array([])



def run_svm_classifier():
    """Main function to perform data loading, training, and evaluation."""
    
    if SHOULD_EXTRACT:
        extract_zip(ZIP_FILE_PATH, EXTRACT_DIR)
        
    if not os.path.exists(EXTRACT_DIR):
        print("\nFATAL ERROR: Extraction failed or 'SHOULD_EXTRACT' is set to False before extraction finished.")
        return
    
    preview_sample_images(EXTRACT_DIR, ['Cat', 'Dog'], num_samples=5)

    X, y = preprocess_and_load_images(EXTRACT_DIR, IMAGE_SIZE)

    if X.shape[0] == 0:
        print("Model training skipped due to no features loaded.")
        return

    print(f"\nTotal Samples Loaded: {X.shape[0]}")
    print(f"Feature Vector Size: {X.shape[1]}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    print("\n--- Training SVC Model (Linear Kernel) ---")
    
    model = SVC(kernel='linear', C=1.0, random_state=42, verbose=True)
    
    model.fit(X_train, y_train)

    print("Training complete.")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Cat', 'Dog'])

    print("\n--- Model Evaluation ---")
    print(f"Overall Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n", report)
    
    print("\nProcess finished.")

if __name__ == '__main__':
    run_svm_classifier()
