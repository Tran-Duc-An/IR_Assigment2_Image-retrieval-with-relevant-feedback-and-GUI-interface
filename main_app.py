import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
from ir_engine import CLIPSearchEngine

class ImageRetrievalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Assignment 02: Flexible Search & Feedback")
        self.root.geometry("1200x900")
        
        self.engine = CLIPSearchEngine()
        self.current_results = [] 
        self.check_vars = [] 
        self.query_img_path = None

        self.setup_ui()

    def setup_ui(self):
        # Top Panel
        control_frame = tk.Frame(self.root, pady=10, bg="#f0f0f0")
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # 1. Load Index
        tk.Button(control_frame, text="1. Load Index", command=self.load_index).pack(side=tk.LEFT, padx=5)
        tk.Label(control_frame, text="|").pack(side=tk.LEFT, padx=5)
        
        # 2. Image Input
        tk.Button(control_frame, text="2. Select Image (Optional)", command=self.select_query_image).pack(side=tk.LEFT, padx=5)
        self.lbl_query = tk.Label(control_frame, text="None", width=15, relief="sunken", bg="white")
        self.lbl_query.pack(side=tk.LEFT, padx=5)
        
        tk.Button(control_frame, text="X", command=self.clear_image, font=("Arial", 8), bg="#ffcccc").pack(side=tk.LEFT)

        # 3. Text Input
        tk.Label(control_frame, text="Text (Optional):").pack(side=tk.LEFT, padx=10)
        self.txt_modifier = tk.Entry(control_frame, width=25)
        self.txt_modifier.pack(side=tk.LEFT, padx=5)
        
        # 4. Search Button
        tk.Button(control_frame, text="SEARCH", command=self.run_search, bg="lightblue", width=10, font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=20)

        # Middle Grid
        self.canvas_container = tk.Frame(self.root)
        self.canvas_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Bottom Feedback
        feedback_frame = tk.Frame(self.root, pady=10, bg="#ddd")
        feedback_frame.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Button(feedback_frame, text="Refine Search (Feedback)", command=self.run_feedback, bg="lightgreen").pack(pady=5)

    def load_index(self):
        file_path = filedialog.askopenfilename(filetypes=[("PyTorch Index", "*.pt")])
        if file_path:
            if self.engine.load_index(file_path):
                messagebox.showinfo("Info", "Index loaded!")
            else:
                messagebox.showerror("Error", "Failed to load index.")

    def select_query_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if path:
            self.query_img_path = path
            self.lbl_query.config(text=os.path.basename(path))

    def clear_image(self):
        self.query_img_path = None
        self.lbl_query.config(text="None")

    def run_search(self):
        # Validation: Must have at least one input AND the database loaded
        if self.engine.image_embeddings is None:
            messagebox.showwarning("Error", "Please load the Index file first.")
            return

        text_input = self.txt_modifier.get().strip()
        
        # Check if BOTH inputs are empty
        if not self.query_img_path and not text_input:
            messagebox.showwarning("Warning", "Please provide either an Image OR Text.")
            return
        
        results = self.engine.create_initial_query(self.query_img_path, text_input)
        self.display_results(results)

    def run_feedback(self):
        if not self.current_results: return
        
        rel_indices = []
        non_rel_indices = []
        
        any_checked = False
        for i, var in enumerate(self.check_vars):
            idx = self.current_results[i]['index']
            if var.get() == 1:
                rel_indices.append(idx)
                any_checked = True
            else:
                non_rel_indices.append(idx)
        
        if not any_checked:
            messagebox.showinfo("Info", "Select at least one relevant image.")
            return

        new_results = self.engine.apply_relevance_feedback(rel_indices, non_rel_indices)
        self.display_results(new_results)

    def display_results(self, results):
        self.current_results = results
        for widget in self.canvas_container.winfo_children():
            widget.destroy()
        self.check_vars = []

        cols = 5
        for i, res in enumerate(results):
            if i >= 15: break
            
            f = tk.Frame(self.canvas_container, bd=2, relief=tk.RIDGE)
            f.grid(row=i//cols, column=i%cols, padx=5, pady=5)

            try:
                img = Image.open(res['path'])
                img.thumbnail((140, 140))
                photo = ImageTk.PhotoImage(img)
                
                l = tk.Label(f, image=photo)
                l.image = photo
                l.pack()
                
                var = tk.IntVar()
                tk.Checkbutton(f, text="Relevant", variable=var).pack()
                self.check_vars.append(var)
            except: pass

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageRetrievalApp(root)
    root.mainloop()