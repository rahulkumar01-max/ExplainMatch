import cv2
import mediapipe as mp
import numpy as np
from deepface import DeepFace
from PIL import Image

mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

def extract_embedding(img_array, model_name="ArcFace"):
    """Extracts a 512-dimensional vector from a given image array."""
    try:
        result = DeepFace.represent(img_path=img_array, model_name=model_name, enforce_detection=False)
        if isinstance(result, list) and len(result) > 0:
            return np.array(result[0]["embedding"])
        return None
    except Exception as e:
        print(f"Error extracting embedding: {e}")
        return None

def draw_face_mesh(img_array):
    """Draws MediaPipe Face Mesh on the image to visualize what the AI analyzes."""
    img_copy = img_array.copy()
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=img_copy,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
                mp_drawing.draw_landmarks(
                    image=img_copy,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())
                mp_drawing.draw_landmarks(
                    image=img_copy,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())
    return img_copy

def crop_eyes_only(img_array):
    """Uses MediaPipe Face Mesh to crop the periocular (eyes) region."""
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            return None
            
        landmarks = results.multi_face_landmarks[0]
        h, w, _ = img_array.shape
        
        xs = [int(lm.x * w) for i, lm in enumerate(landmarks.landmark) if i in [33, 133, 362, 263, 10, 152]]
        
        x_min, x_max = max(0, min(xs) - 20), min(w, max(xs) + 20)
        eye_y_indices = [int(landmarks.landmark[i].y * h) for i in [159, 145, 386, 374, 9, 8]] 
        y_min, y_max = max(0, min(eye_y_indices) - 30), min(h, max(eye_y_indices) + 30)
        
        return img_array[y_min:y_max, x_min:x_max]

def get_fused_embedding(masked_img, eyes_img, weights=(0.6, 0.4)):
    """Extract embeddings from both images and fuse them."""
    emb_masked = extract_embedding(masked_img)
    emb_eyes = extract_embedding(eyes_img)
    
    if emb_masked is None or emb_eyes is None:
        return None
        
    fused = (emb_masked * weights[0]) + (emb_eyes * weights[1])
    return fused / np.linalg.norm(fused)
