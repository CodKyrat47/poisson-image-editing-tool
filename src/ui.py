import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import customtkinter as ctk
from PIL import Image, ImageTk, ImageDraw
import numpy as np
import poisson_solver

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class PoissonApp:
    """
    Main Graphical User Interface (GUI) class.
    Handles image loading, mask drawing, user interactions
    and calls to the mathematical solver.
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("Poisson Image Editing")
        
        self.target_img = None
        self.current_working_img = None
        
        # Variable for local filters
        self.target_points = []
        self.target_mask = None
        
        # Variable for cloning
        self.source_img = None
        self.source_points = []
        self.source_mask = None
        
        self.src_zoom = 1.0
        self.tgt_zoom = 1.0
        
        # Offset (Y, X) between the source mask and its position on the target
        self.offset = [0.0, 0.0]
        
        # Variables to handle dragging of the preview on the target
        self.is_dragging = False
        self.last_x = 0
        self.last_y = 0
        
        self.CLONING_MODES = ["seamless", "mixed", "monochrome"]
        self.FILTER_MODES = ["flattening", "color_change", "illumination", "tiling"]
        
        self.setup_ui()

    def setup_ui(self):
        """
        Initializes and positions all widgets in the main window.
        Uses a grid layout dividing the screen into Sidebar (left) and Main Area (right).
        """
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self.root, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(6, weight=1)
        self.logo_label = ctk.CTkLabel(self.sidebar, text="Poisson Editing", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Operation choice
        self.op_label = ctk.CTkLabel(self.sidebar, text="1. Operation:", anchor="w")
        self.op_label.grid(row=1, column=0, padx=20, pady=(10, 0), sticky="w")
        self.op_type = ctk.StringVar(value="cloning")
        self.radio_cloning = ctk.CTkRadioButton(self.sidebar, text="Cloning", variable=self.op_type, value="cloning", command=self.update_ui_state)
        self.radio_cloning.grid(row=2, column=0, padx=30, pady=5, sticky="w")
        self.radio_filter = ctk.CTkRadioButton(self.sidebar, text="Filter", variable=self.op_type, value="filter", command=self.update_ui_state)
        self.radio_filter.grid(row=3, column=0, padx=30, pady=5, sticky="w")

        # Algorithm choice
        self.algo_label = ctk.CTkLabel(self.sidebar, text="2. Algorithm:", anchor="w")
        self.algo_label.grid(row=4, column=0, padx=20, pady=(15, 0), sticky="w")
        self.algo_var = ctk.StringVar()
        self.algo_menu = ctk.CTkOptionMenu(self.sidebar, variable=self.algo_var, values=self.CLONING_MODES)
        self.algo_menu.grid(row=5, column=0, padx=20, pady=10, sticky="ew")

        # "APPLY" button that starts calculations
        self.btn_apply = ctk.CTkButton(self.sidebar, text="APPLY", fg_color="#2ecc71", hover_color="#27ae60", font=ctk.CTkFont(weight="bold"), command=self.run_poisson)
        self.btn_apply.grid(row=7, column=0, padx=20, pady=10)
        
        # Button to reset the current work on the target to the original image
        self.btn_reset = ctk.CTkButton(self.sidebar, text="Reset", fg_color="#e74c3c", hover_color="#c0392b", command=self.reset_all)
        self.btn_reset.grid(row=8, column=0, padx=20, pady=10)
        
        # Button to save the resulting image
        self.btn_save = ctk.CTkButton(self.sidebar, text="Save Result", fg_color="#34495e", command=self.save_result)
        self.btn_save.grid(row=9, column=0, padx=20, pady=(10, 5))

        # Source Scale
        self.scale_label = ctk.CTkLabel(self.sidebar, text="3. Source Scale:", anchor="w")
        self.scale_label.grid(row=10, column=0, padx=20, pady=(15, 0), sticky="w")
        
        # Slider to interactively resize the object to be pasted
        self.src_scale_var = ctk.DoubleVar(value=1.0)
        self.src_scale_slider = ctk.CTkSlider(self.sidebar, from_=0.1, to=3.0, variable=self.src_scale_var, command=lambda _: self.display_tgt())
        self.src_scale_slider.grid(row=11, column=0, padx=20, pady=5, sticky="ew")
        self.scale_val_label = ctk.CTkLabel(self.sidebar, text="1.00x")
        self.scale_val_label.grid(row=12, column=0, padx=20, pady=(0, 10))
        self.src_scale_var.trace_add("write", lambda *args: self.scale_val_label.configure(text=f"{self.src_scale_var.get():.2f}x"))

        # Image Area on the right
        self.main_frame = ctk.CTkFrame(self.root, corner_radius=10)
        self.main_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.main_frame.grid_columnconfigure((0, 1), weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.src_panel = self.create_image_panel(self.main_frame, "Source", "src", 0)
        self.tgt_panel = self.create_image_panel(self.main_frame, "Destination (Drag & Drop)", "tgt", 1)

        # Status bar
        self.status_bar = ctk.CTkLabel(self.root, text="Ready.", anchor="w", fg_color="transparent", font=ctk.CTkFont(size=12))
        self.status_bar.grid(row=1, column=0, columnspan=2, padx=20, pady=(0, 5), sticky="ew")

        self.update_ui_state()

    def create_image_panel(self, parent, title, p_type, col):
        """
        Creates a single panel containing a label, control buttons, and a scrollable Canvas.
        
        Input:
        - parent: the parent widget.
        - title: title to show at the top.
        - p_type: "src" (source) or "tgt" (target) to differentiate event bindings.
        - col: the column in which to place the panel in the parent's grid.
        """
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=0, column=col, sticky="nsew", padx=5, pady=5)
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        # Title and Buttons
        header = ctk.CTkFrame(frame, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        lbl = ctk.CTkLabel(header, text=title, font=ctk.CTkFont(size=14, weight="bold"))
        lbl.pack(side="left", padx=5)

        # Load and Clear buttons
        btn_load = ctk.CTkButton(header, text="Load", width=60, height=24, command=self.load_source if p_type=="src" else self.load_target)
        btn_load.pack(side="left", padx=2)
        btn_clear = ctk.CTkButton(header, text="Clear", width=60, height=24, fg_color="#7f8c8d", command=self.reset_src_mask if p_type=="src" else self.reset_tgt_mask)
        btn_clear.pack(side="left", padx=2)

        # Zoom buttons (+ and -)
        btn_zm = ctk.CTkButton(header, text="-", width=30, height=24, command=lambda: self.change_zoom(p_type, 0.8))
        btn_zm.pack(side="right", padx=2)
        btn_zp = ctk.CTkButton(header, text="+", width=30, height=24, command=lambda: self.change_zoom(p_type, 1.2))
        btn_zp.pack(side="right", padx=2)

        # Drawing Area
        c_frame = tk.Frame(frame, bg="#1e1e1e")
        c_frame.grid(row=1, column=0, sticky="nsew")
        
        # Scrollbars to navigate large images
        vbar = tk.Scrollbar(c_frame, orient=tk.VERTICAL)
        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        hbar = tk.Scrollbar(c_frame, orient=tk.HORIZONTAL)
        hbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas = tk.Canvas(c_frame, bg="#1e1e1e", highlightthickness=0, xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vbar.config(command=canvas.yview)
        hbar.config(command=canvas.xview)
        
        # Event Assignment
        # <Button-1>: Left mouse button click.
        # <B1-Motion>: Mouse movement while holding the left button down.
        # <ButtonRelease-1>: Left button release.
        # <Double-Button-1>: Double click (used to close the polygon).
        if p_type == "src":
            self.src_canvas = canvas
            self.src_panel_obj = frame
            canvas.bind("<Button-1>", self.on_src_click)
            canvas.bind("<Double-Button-1>", self.close_src_mask)
        else:
            self.tgt_canvas = canvas
            canvas.bind("<Button-1>", self.on_tgt_press)
            canvas.bind("<B1-Motion>", self.on_tgt_drag)
            canvas.bind("<ButtonRelease-1>", self.on_tgt_release)
            canvas.bind("<Double-Button-1>", self.close_tgt_mask)
        return frame

    def update_ui_state(self):
        """
        Adapts the interface based on the selected mode (Cloning vs Filter).
        Hides the Source panel if it is not necessary.
        """
        if self.op_type.get() == "cloning":
            self.algo_menu.configure(values=self.CLONING_MODES)
            self.algo_var.set(self.CLONING_MODES[0])
            self.src_panel_obj.grid(row=0, column=0, sticky="nsew") # Show source
            self.status_bar.configure(text="CLONING MODE: Load images, draw the mask on the source and drag it onto the target.")
        else:
            self.algo_menu.configure(values=self.FILTER_MODES)
            self.algo_var.set(self.FILTER_MODES[0])
            self.src_panel_obj.grid_forget() # Hide source
            self.status_bar.configure(text="FILTER MODE: Draw the mask directly on the destination image.")

    def change_zoom(self, p_type, factor):
        """Updates the zoom multiplier and redraws the canvas."""
        if p_type == "src": 
            self.src_zoom *= factor
            self.display_src()
        else: 
            self.tgt_zoom *= factor
            self.display_tgt()

    def display_src(self):
        """Draws the Source image and the red polygon on the Canvas."""
        if not self.source_img: return
        w, h = self.source_img.size
        # Apply zoom
        nw, nh = int(w * self.src_zoom), int(h * self.src_zoom)
        # resize: use LANCZOS to maintain high image quality even when scaled
        self.src_tk = ImageTk.PhotoImage(self.source_img.resize((nw, nh), Image.Resampling.LANCZOS))
        self.src_canvas.delete("all")
        self.src_canvas.create_image(0, 0, anchor=tk.NW, image=self.src_tk)
        self.src_canvas.config(scrollregion=(0, 0, nw, nh))
        self.draw_points(self.src_canvas, self.source_points, self.source_mask, self.src_zoom, "#e74c3c")

    def display_tgt(self):
        """
        Draws the Destination image (Target) and handles the preview.
        """
        if not self.current_working_img: return
        w, h = self.current_working_img.size
        nw, nh = int(w * self.tgt_zoom), int(h * self.tgt_zoom)
        self.tgt_tk = ImageTk.PhotoImage(self.current_working_img.resize((nw, nh), Image.Resampling.LANCZOS))
        
        self.tgt_canvas.delete("all")
        self.tgt_canvas.create_image(0, 0, anchor=tk.NW, image=self.tgt_tk)
        self.tgt_canvas.config(scrollregion=(0, 0, nw, nh))
        
        # Draw local points (Filters)
        self.draw_points(self.tgt_canvas, self.target_points, self.target_mask, self.tgt_zoom, "#3498db")
        
        # Cloning Preview
        if self.op_type.get() == "cloning" and self.source_points:
            z = self.tgt_zoom
            s = self.src_scale_var.get()
            
            # We calculate where to draw the points on the Target.
            # 1. Multiply by 's' to apply scaling.
            # 2. Add 'offset' to apply displacement.
            # 3. Multiply by 'z' to adapt to the window's zoom.
            preview_pts = [((px * s + self.offset[1])*z, (py * s + self.offset[0])*z) for px, py in self.source_points]
            
            if self.source_mask:
                bbox = self.source_mask.getbbox()
                if bbox:
                    s_final = s * z
                    # We crop and mask the relevant part of the source
                    crop_src = self.source_img.crop(bbox).copy()
                    crop_mask = self.source_mask.crop(bbox)
                    crop_src.putalpha(crop_mask)
                    
                    # Resizing (we use BILINEAR for speed during dragging)
                    nw_s, nh_s = int(crop_src.width * s_final), int(crop_src.height * s_final)
                    if nw_s > 0 and nh_s > 0:
                        preview_img = crop_src.resize((nw_s, nh_s), Image.Resampling.BILINEAR)
                        self.preview_tk = ImageTk.PhotoImage(preview_img)
                        # Position on target: the source origin (0,0) goes to (offset[1], offset[0])
                        # So the point (bbox[0], bbox[1]) goes to (offset[1] + bbox[0]*s, offset[0] + bbox[1]*s)
                        px = (self.offset[1] + bbox[0] * s) * z
                        py = (self.offset[0] + bbox[1] * s) * z
                        self.tgt_canvas.create_image(px, py, anchor=tk.NW, image=self.preview_tk, tags="preview")
            elif not self.source_mask:
                # If the user is still clicking, we only draw disconnected lines
                for i in range(1, len(preview_pts)):
                    self.tgt_canvas.create_line(preview_pts[i-1], preview_pts[i], fill="#e74c3c", width=2, tags="preview")

    def draw_points(self, canvas, points, mask_done, zoom, color):
        """Helper to draw a polygon point by point."""
        for i, (x, y) in enumerate(points):
            sx, sy = x * zoom, y * zoom
            # Create a dot for each click
            canvas.create_oval(sx-2, sy-2, sx+2, sy+2, fill=color, outline="white")
            if i > 0:
                # Connect the previous point to this one with a line
                canvas.create_line(points[i-1][0]*zoom, points[i-1][1]*zoom, sx, sy, fill=color, width=2)
        # If the mask is completed (double click), close the shape by joining the last point to the first
        if mask_done and len(points) > 2:
            canvas.create_line(points[-1][0]*zoom, points[-1][1]*zoom, points[0][0]*zoom, points[0][1]*zoom, fill=color, width=2)

    def load_source(self):
        """Opens a dialog box to load the Source image via PIL."""
        path = filedialog.askopenfilename()
        if path: 
            self.source_img = Image.open(path).convert("RGB")
            self.reset_src_mask()

    def load_target(self):
        """Opens a dialog box to load the Target image via PIL."""
        path = filedialog.askopenfilename()
        if path:
            self.target_img = Image.open(path).convert("RGB")
            # current_working_img is the one we will see change after Poisson
            self.current_working_img = self.target_img.copy()
            self.reset_tgt_mask()

    def on_src_click(self, event):
        """Registers a new point on the Source mask where the user clicked."""
        if not self.source_img: return
        # event.x/y are screen coordinates and canvas.canvasx/y transforms them into image coordinates
        # We divide by zoom to get the REAL coordinates of the original image
        self.source_points.append((self.src_canvas.canvasx(event.x)/self.src_zoom, self.src_canvas.canvasy(event.y)/self.src_zoom))
        self.display_src()

    def close_src_mask(self, event):
        """Transforms the clicked points (vector) into a mask image (black/white raster)."""
        if len(self.source_points) < 3: return # A polygon requires at least 3 points
        # Create an empty "L" (8-bit pixels, black and white) image (0=Black)
        self.source_mask = Image.new("L", self.source_img.size, 0)
        # Draw the white (255) polygon filling the area
        ImageDraw.Draw(self.source_mask).polygon(self.source_points, fill=255)
        self.display_src()

    def on_tgt_press(self, event):
        """
        Handles click on the Target.
        - If in Filter: adds a point to draw the mask.
        - If in Cloning: starts the Drag&Drop operation of the yellow preview.
        """
        if not self.current_working_img: return
        cx, cy = self.tgt_canvas.canvasx(event.x), self.tgt_canvas.canvasy(event.y)
        
        if self.op_type.get() == "filter":
            self.target_points.append((cx/self.tgt_zoom, cy/self.tgt_zoom))
            self.display_tgt()
        else:
            if self.source_points:
                self.is_dragging = True
                self.last_x, self.last_y = cx, cy
                # If clicking for the first time, "jump" the preview directly to the mouse center.
                if self.offset == [0.0, 0.0]:
                    s = self.src_scale_var.get()
                    pts = np.array(self.source_points)
                    center = pts.mean(axis=0) # Geometric center of the drawn shape
                    # The offset is the distance between where we want the object (mouse) and its scaled position.
                    self.offset = [cy/self.tgt_zoom - center[1]*s, cx/self.tgt_zoom - center[0]*s]
                    self.display_tgt()

    def on_tgt_drag(self, event):
        """Updates the offset while the mouse is dragged, moving the preview."""
        if self.is_dragging and self.op_type.get() == "cloning":
            cx, cy = self.tgt_canvas.canvasx(event.x), self.tgt_canvas.canvasy(event.y)
            # Calculate the real displacement on the canvas
            dx = (cx - self.last_x) / self.tgt_zoom
            dy = (cy - self.last_y) / self.tgt_zoom
            # Update the offset keeping decimals for precision
            self.offset[0] += dy
            self.offset[1] += dx
            # Prepare the last point for the next movement
            self.last_x, self.last_y = cx, cy
            self.display_tgt()

    def on_tgt_release(self, event):
        """Ends the drag."""
        self.is_dragging = False

    def close_tgt_mask(self, event):
        """Like close_src_mask, but for the Target (used in Local Filters)."""
        if len(self.target_points) < 3: return
        self.target_mask = Image.new("L", self.current_working_img.size, 0)
        ImageDraw.Draw(self.target_mask).polygon(self.target_points, fill=255)
        self.display_tgt()

    def run_poisson(self):
        """
        Gathers all data from the interface and calls the mathematical 'engine' (poisson_solver.py).
        """
        if not self.current_working_img: return
        mode, kwargs = self.algo_var.get(), {}
        
        # Image and Mask Preparation (conversion from PIL image to NumPy array)
        if self.op_type.get() == "cloning":
            if not self.source_mask: return
            
            s = self.src_scale_var.get()
            if abs(s - 1.0) > 1e-3:
                # If the slider is not at 1.0x, resize the source before giving it to the solver
                new_size = (int(self.source_img.width * s), int(self.source_img.height * s))
                src_img_scaled = self.source_img.resize(new_size, Image.Resampling.LANCZOS)
                # IMPORTANT: NEAREST for the mask to not blur the black/white edges
                src_mask_scaled = self.source_mask.resize(new_size, Image.Resampling.NEAREST)
                src, mask = np.array(src_img_scaled), np.array(src_mask_scaled)
            else:
                src, mask = np.array(self.source_img), np.array(self.source_mask)
            
            # Pass the offset as a tuple of integers (required for array indexing)
            off = (int(self.offset[0]), int(self.offset[1]))
        else:
            # For filters, we work entirely on the Target image
            if not self.target_mask: return
            src, mask, off = np.array(self.current_working_img), np.array(self.target_mask), (0, 0)
            
            # Dialog boxes to ask for extra parameters based on the mode
            if mode == "flattening":
                val = simpledialog.askfloat("Flattening", "Threshold (0-100, def 10.0):", initialvalue=10.0)
                if val is None: return
                kwargs['flatten_threshold'] = val
            elif mode == "illumination":
                val = simpledialog.askfloat("Illumination", "Factor (e.g., 1.5):", initialvalue=1.5)
                if val is None: return
                kwargs['illum_factor'] = val
            elif mode == "color_change":
                val = simpledialog.askstring("Color Change", "R, G, B factors:", initialvalue="1.5, 0.5, 0.5")
                if val is None: return
                try:
                    kwargs['color_factors'] = tuple(float(x.strip()) for x in val.split(','))
                except: return

        # Call to poisson_solver
        self.status_bar.configure(text="Calculating... Please wait.")
        self.root.update()
        try:
            res = poisson_solver.solve_poisson(src, np.array(self.current_working_img), mask, off, mode, **kwargs)
            self.current_working_img = Image.fromarray(res)

            if self.op_type.get() == "cloning":
                self.reset_src_mask()
            self.reset_tgt_mask()
            
            self.status_bar.configure(text="Processing completed.")
        except Exception as e: 
            messagebox.showerror("Error", str(e))
            self.status_bar.configure(text="Error during calculation.")

    # Functions to clean up variables
    def reset_src_mask(self): self.source_points = []; self.source_mask = None; self.display_src()
    def reset_tgt_mask(self): self.target_points = []; self.target_mask = None; self.offset = [0.0, 0.0]; self.display_tgt()
    def reset_all(self):
        # Restores the original target image cancelling all processing done
        if self.target_img: self.current_working_img = self.target_img.copy(); self.reset_tgt_mask()

    def save_result(self):
        """Saves the processed image as a file on disk."""
        if not self.current_working_img: return
        path = filedialog.asksaveasfilename(defaultextension=".png")
        if path: self.current_working_img.save(path)

if __name__ == "__main__":
    root = ctk.CTk()
    root.geometry("1200x850")
    app = PoissonApp(root)
    root.mainloop()
