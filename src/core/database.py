import faiss
import numpy as np
import pickle
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "../../data/faiss_index.bin")
META_PATH = os.path.join(os.path.dirname(__file__), "../../data/metadata.pkl")

class VectorDB:
    def __init__(self, dim=512):
        self.dim = dim
        if os.path.exists(DB_PATH) and os.path.exists(META_PATH):
            self.index = faiss.read_index(DB_PATH)
            with open(META_PATH, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(dim) # Inner product (cosine sim for normalized vectors)
            self.metadata = []
            
    def add_person(self, person_id, embedding):
        emb = embedding / np.linalg.norm(embedding)
        emb = emb.reshape(1, -1).astype(np.float32)
        self.index.add(emb)
        self.metadata.append({"id": person_id})
        self.save()
        
    def search(self, embedding, top_k=5):
        if self.index.ntotal == 0:
            return []
            
        emb = embedding / np.linalg.norm(embedding)
        emb = emb.reshape(1, -1).astype(np.float32)
        
        # faiss.IndexFlatIP returns the inner product. If vectors are normalized, it is cosine similarity
        scores, indices = self.index.search(emb, top_k)
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx != -1:
                # To handle float ranges slightly above 1 due to precision, clip it to 1.0 max
                similarity = min(1.0, float(scores[0][i]))
                results.append({
                    "score": similarity,
                    "id": self.metadata[idx]["id"]
                })
        return results
        
    def save(self):
        faiss.write_index(self.index, DB_PATH)
        with open(META_PATH, 'wb') as f:
            pickle.dump(self.metadata, f)
