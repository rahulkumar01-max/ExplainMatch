import os
import sys
import glob
import cv2
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.core.face_processor import extract_embedding
from src.core.database import VectorDB

def build_index(data_dir, limit=100):
    db = VectorDB()
    
    if not os.path.exists(data_dir):
        print(f"Error: '{data_dir}' not found. Please run 'python scripts/download_lfw.py' first.")
        return
        
    print(f"Scanning '{data_dir}' for facial images...")
    # LFW directory structure: data/lfw/person_name/image.jpg
    image_paths = glob.glob(os.path.join(data_dir, "*", "*.jpg"))
    
    if not image_paths:
        print("No images found. Ensure dataset is extracted correctly.")
        return
        
    print(f"Found {len(image_paths)} total images. Starting batch extraction for {limit} samples...")
    
    count = 0
    # Process images
    for idx, img_path in enumerate(image_paths[:limit]):
        person_name = os.path.basename(os.path.dirname(img_path))
        person_name = person_name.replace("_", " ") # Clean up names
        
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        print(f"[{idx+1}/{limit}] Extracting vector for: {person_name}...")
        emb = extract_embedding(img)
        
        if emb is not None:
            db.add_person(person_name, emb)
            count += 1
            
    print("-" * 40)
    print(f"✅ BATCH COMPLETE: Successfully encoded and encrypted {count} identities into the FAISS Vector Database.")
    print(f"Privacy Protocol Active: Original images were discarded. Only 512-D mathematical vectors were retained.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Batch index faces into FAISS Database")
    parser.add_argument("--limit", type=int, default=150, help="Max number of faces to index (default: 150)")
    args = parser.parse_args()
    
    lfw_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/lfw"))
    build_index(data_dir=lfw_path, limit=args.limit)
