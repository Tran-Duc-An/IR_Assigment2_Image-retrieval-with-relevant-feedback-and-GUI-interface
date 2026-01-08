import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

class CLIPSearchEngine:
    def __init__(self):
        print("Loading CLIP model...")
        
        # GPU Check
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps" 
        else:
            self.device = "cpu"
            
        print(f"✅ Engine running on: {self.device.upper()}")

        self.model_name = "openai/clip-vit-base-patch32"
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        
        self.image_paths = []
        self.image_embeddings = None 
        self.current_query_vector = None 

    def load_index(self, index_file_path):
        """Loads the pre-computed embeddings from .pt file"""
        try:
            print(f"Loading index from {index_file_path}...")
            data = torch.load(index_file_path, map_location=self.device)
            self.image_paths = data["paths"]
            self.image_embeddings = data["embeddings"].to(self.device)
            print(f"Loaded {len(self.image_paths)} images from index.")
            return True
        except Exception as e:
            print(f"Error loading index: {e}")
            return False

    def create_initial_query(self, query_image_path=None, text_modifier=None):
        """
        Flexible Query Creation:
        - Image Only
        - Text Only
        - Image + Text (Composed)
        """
        img_vec = None
        text_vec = None

        # 1. Encode Image (if provided)
        if query_image_path:
            try:
                image = Image.open(query_image_path)
                img_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    img_vec = self.model.get_image_features(**img_inputs)
                    img_vec = img_vec / img_vec.norm(dim=-1, keepdim=True)
            except Exception as e:
                print(f"Error encoding image: {e}")

        # 2. Encode Text (if provided)
        if text_modifier and text_modifier.strip():
            try:
                text_inputs = self.processor(text=[text_modifier], return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    text_vec = self.model.get_text_features(**text_inputs)
                    text_vec = text_vec / text_vec.norm(dim=-1, keepdim=True)
            except Exception as e:
                print(f"Error encoding text: {e}")

        # 3. Combine Logic
        if img_vec is not None and text_vec is not None:
            # Both provided: Average them
            self.current_query_vector = (img_vec + text_vec) / 2.0
        elif img_vec is not None:
            # Image only
            self.current_query_vector = img_vec
        elif text_vec is not None:
            # Text only
            self.current_query_vector = text_vec
        else:
            # Neither provided
            print("Error: No input provided for search.")
            return []

        # Final Normalization
        self.current_query_vector = self.current_query_vector / self.current_query_vector.norm(dim=-1, keepdim=True)
        return self.search()

    def apply_relevance_feedback(self, relevant_indices, non_relevant_indices):
        if self.current_query_vector is None: return []

        alpha, beta, gamma = 1.0, 0.75, 0.25
        q_old = self.current_query_vector.cpu()
        
        # Calculate Mean of Relevant
        if relevant_indices:
            mean_rel = torch.mean(self.image_embeddings[relevant_indices], dim=0, keepdim=True)
        else:
            mean_rel = torch.zeros_like(q_old)

        # Calculate Mean of Non-Relevant
        if non_relevant_indices:
            mean_non_rel = torch.mean(self.image_embeddings[non_relevant_indices], dim=0, keepdim=True)
        else:
            mean_non_rel = torch.zeros_like(q_old)

        # Rocchio Update
        q_new = (alpha * q_old) + (beta * mean_rel.to(self.device)) - (gamma * mean_non_rel.to(self.device))
        q_new = q_new / q_new.norm(dim=-1, keepdim=True)
        self.current_query_vector = q_new.to(self.device)
        
        return self.search()

    def search(self, top_k=15):
        if self.image_embeddings is None: return []
        
        scores = self.current_query_vector @ self.image_embeddings.T
        scores = scores.squeeze(0)
        
        top_scores, top_indices = torch.topk(scores, k=min(top_k, len(self.image_paths)))
        
        results = []
        for idx in top_indices:
            results.append({
                'index': idx.item(),
                'path': self.image_paths[idx.item()],
                'score': scores[idx].item()
            })
        return results