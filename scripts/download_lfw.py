import os
import cv2
import numpy as np

data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/lfw"))

def download_lfw_sklearn():
    print("Fetching LFW dataset via scikit-learn...")
    try:
        from sklearn.datasets import fetch_lfw_people
        lfw_people = fetch_lfw_people(min_faces_per_person=2, resize=1.0, color=True)
        
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            
        print(f"Downloaded {len(lfw_people.images)} images. Saving to disk...")
        
        for i, (image, target) in enumerate(zip(lfw_people.images, lfw_people.target)):
            person_name = lfw_people.target_names[target].replace(" ", "_")
            person_dir = os.path.join(data_dir, person_name)
            
            if not os.path.exists(person_dir):
                os.makedirs(person_dir)
                
            # Scikit-learn images are RGB float32 [0, 1]. Convert to BGR uint8 [0, 255]
            img_bgr = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img_path = os.path.join(person_dir, f"image_{i:04d}.jpg")
            
            cv2.imwrite(img_path, img_bgr)
            
        print(f"Successfully saved images to {data_dir}")
        
    except Exception as e:
        print(f"Error fetching dataset: {e}")
        print("Note: The primary LFW server might be down. Please place custom face images in 'data/lfw/' manually.")

if __name__ == "__main__":
    download_lfw_sklearn()
