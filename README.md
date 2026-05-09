# ExplainMatch
AI-Powered Partial Face Recognition System

## Overview
ExplainMatch is a privacy-first, multimodal partial face recognition system. It supports fusing two inputs (e.g., masked face and eyes-only image) to accurately match individuals even when parts of their face are occluded. 

## Project Structure
```
/explainmatch
    /data               - Stores datasets and the FAISS vector database
    /models             - DeepFace downloads model weights automatically to ~/.deepface
    /scripts
        download_lfw.py - Script to download Labeled Faces in the Wild dataset
    /src
        /core
            database.py       - FAISS integration for storing/searching vectors
            face_processor.py - Extracts face embeddings using DeepFace
        /ui
            app.py            - Streamlit web dashboard
    requirements.txt
```

## Setup Instructions

1. **Install Dependencies**
   Navigate to the project root and install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Sample Data (Optional)**
   If you want to test with real images, download the LFW dataset (170MB):
   ```bash
   python scripts/download_lfw.py
   ```
   You can register a few of these faces in the database to test matching.

3. **Run the App**
   Start the Streamlit interface:
   ```bash
   streamlit run src/ui/app.py
   ```

## Privacy & Ethics
This application NEVER saves uploaded photos to disk. It extracts a 512-dimensional mathematical embedding and discards the image immediately. It is fully GDPR compliant.
