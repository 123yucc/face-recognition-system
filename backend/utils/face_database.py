import os
import json
import numpy as np
from PIL import Image
import pickle
from datetime import datetime
import uuid


class FaceDatabase:
    """人脸数据库管理类（支持学号）"""
    
    def __init__(self, db_path='data/face_database'):
        self.db_path = db_path
        self.embeddings_file = os.path.join(db_path, 'embeddings.pkl')
        self.metadata_file = os.path.join(db_path, 'metadata.json')
        self.images_dir = os.path.join(db_path, 'images')
        
        os.makedirs(self.db_path, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)
        
        self.embeddings = {}
        self.metadata = {}
        self._load_database()
    
    def _load_database(self):
        try:
            if os.path.exists(self.embeddings_file):
                with open(self.embeddings_file, 'rb') as f:
                    self.embeddings = pickle.load(f)
            
            if os.path.exists(self.metadata_file):
                with open(self.metadata_file, 'r') as f:
                    self.metadata = json.load(f)
            
            print(f"Database loaded: {len(self.embeddings)} faces")
            
        except Exception as e:
            print(f"Error loading database: {e}")
            self.embeddings = {}
            self.metadata = {}
    
    def _save_database(self):
        try:
            with open(self.embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
            
        except Exception as e:
            print(f"Error saving database: {e}")
    
    # ✅ 增加 student_id 参数
    def add_face(self, name, embedding, face_image=None, student_id=""):
        face_id = str(uuid.uuid4())
        
        embedding = np.array(embedding, dtype=np.float32)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        self.embeddings[face_id] = embedding
        
        image_path = None
        if face_image is not None:
            image_filename = f"{face_id}.jpg"
            image_path = os.path.join(self.images_dir, image_filename)
            
            if isinstance(face_image, np.ndarray):
                face_image = Image.fromarray(face_image)
            
            face_image.save(image_path)
        
        # ✅ 保存学号 student_id
        self.metadata[face_id] = {
            'name': name,
            'student_id': student_id,  # ✅ 学号
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path,
            'embedding_shape': embedding.shape
        }
        
        self._save_database()
        return face_id
    
    def _normalize(self, x):
        x = np.array(x, dtype=np.float32)
        return x / (np.linalg.norm(x) + 1e-8)

    def search_face(self, embedding, threshold=0.6):
        if len(self.embeddings) == 0:
            return None

        embedding = self._normalize(embedding)

        best_match = None
        best_similarity = -1

        for face_id, db_embedding in self.embeddings.items():
            similarity = np.dot(embedding, db_embedding)

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = face_id

        if best_similarity >= threshold:
            return {
                'face_id': best_match,
                'name': self.metadata[best_match]['name'],
                'student_id': self.metadata[best_match].get('student_id', ''),  # ✅ 返回学号
                'similarity': float(best_similarity),
                'metadata': self.metadata[best_match]
            }

        return None
    
    def search_top_k(self, embedding, k=5, threshold=0.0):
        if len(self.embeddings) == 0:
            return []
        
        embedding = self._normalize(embedding)
        results = []
        
        for face_id, db_embedding in self.embeddings.items():
            db_embedding = self._normalize(db_embedding)
            similarity = np.dot(embedding, db_embedding)
            
            if similarity >= threshold:
                results.append({
                    'face_id': face_id,
                    'name': self.metadata[face_id]['name'],
                    'student_id': self.metadata[face_id].get('student_id', ''),  # ✅ 学号
                    'similarity': float(similarity),
                    'metadata': self.metadata[face_id]
                })
        
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:k]
    
    def delete_face(self, face_id):
        if face_id not in self.embeddings:
            return False
        
        if face_id in self.metadata and self.metadata[face_id].get('image_path'):
            image_path = self.metadata[face_id]['image_path']
            if os.path.exists(image_path):
                os.remove(image_path)
        
        del self.embeddings[face_id]
        del self.metadata[face_id]
        
        self._save_database()
        return True
    
    # ✅ 支持修改学号
    def update_name(self, face_id, new_name, new_student_id=None):
        if face_id not in self.metadata:
            return False
        
        self.metadata[face_id]['name'] = new_name
        if new_student_id is not None:
            self.metadata[face_id]['student_id'] = new_student_id  # ✅ 修改学号
            
        self.metadata[face_id]['updated_at'] = datetime.now().isoformat()
        self._save_database()
        return True
    
    def list_all_faces(self):
        faces = []
        for face_id, meta in self.metadata.items():
            face_info = {
                'face_id': face_id,
                'name': meta['name'],
                'student_id': meta.get('student_id', ''),  # ✅ 学号
                'timestamp': meta['timestamp'],
                'has_image': meta.get('image_path') is not None
            }
            
            if meta.get('image_path') and os.path.exists(meta['image_path']):
                try:
                    import base64
                    with open(meta['image_path'], 'rb') as f:
                        image_data = base64.b64encode(f.read()).decode('utf-8')
                        face_info['avatar'] = f"data:image/jpeg;base64,{image_data}"
                except:
                    pass
            
            faces.append(face_info)
        return faces
    
    def get_face_by_name(self, name):
        results = []
        for face_id, meta in self.metadata.items():
            if meta['name'].lower() == name.lower():
                results.append({
                    'face_id': face_id,
                    'metadata': meta,
                    'embedding': self.embeddings[face_id]
                })
        return results
    
    def clear_all(self):
        for face_id in list(self.metadata.keys()):
            self.delete_face(face_id)
        
        self.embeddings = {}
        self.metadata = {}
        self._save_database()
    
    def get_size(self):
        return len(self.embeddings)
    
    def get_statistics(self):
        names = [meta['name'] for meta in self.metadata.values()]
        unique_names = set(names)
        
        return {
            'total_faces': len(self.embeddings),
            'unique_people': len(unique_names),
            'name_distribution': {name: names.count(name) for name in unique_names}
        }