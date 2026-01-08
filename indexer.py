import os
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# ==========================================
# CONFIGURATION: ENTER YOUR PATH HERE
# Tip: Use forward slashes '/' even on Windows, or use r"C:\path\..."
# ==========================================
DATASET_FOLDER = "archive" 

# ==========================================

def create_index():
    # 1. Check Path
    if not os.path.exists(DATASET_FOLDER):
        print(f"Error: The folder '{DATASET_FOLDER}' does not exist.")
        print("Please update the DATASET_FOLDER variable in the script.")
        return

    # 2. Setup Model (Auto-detects GPU)
    print("Loading CLIP model for indexing...")
    
    if torch.cuda.is_available():
        device = "cuda"
        print("✅ Mode: NVIDIA GPU (CUDA)")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("✅ Mode: Apple Silicon GPU (MPS)")
    else:
        device = "cpu"
        print("⚠️ Mode: CPU")

    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)

    # 3. Scan Images
    valid_extensions = ('.jpg', '.jpeg', '.png')
    # List all valid images
    image_paths = [os.path.join(DATASET_FOLDER, f) for f in os.listdir(DATASET_FOLDER) 
                   if f.lower().endswith(valid_extensions)]
    
    if not image_paths:
        print(f"No images found in {DATASET_FOLDER}")
        return

    print(f"Found {len(image_paths)} images. Encoding...")
    embeddings = []
    
    # 4. Compute Embeddings
    for i, img_path in enumerate(image_paths):
        try:
            image = Image.open(img_path)
            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = model.get_image_features(**inputs)
                emb = emb / emb.norm(dim=-1, keepdim=True) # Normalize
                embeddings.append(emb.cpu())
            
            # Print progress every 10 images
            if (i+1) % 10 == 0:
                print(f"Processed {i+1}/{len(image_paths)}")
                
        except Exception as e:
            print(f"Error skipping {img_path}: {e}")

    # 5. Save to File
    if embeddings:
        final_embeddings = torch.cat(embeddings, dim=0)
        save_data = {
            "paths": image_paths,
            "embeddings": final_embeddings
        }
        # Save in the current directory
        torch.save(save_data, "index.pt")
        print(f"\nSuccess! Saved {len(image_paths)} images to 'index.pt'.")
    else:
        print("Failed to create index.")

if __name__ == "__main__":
    create_index()