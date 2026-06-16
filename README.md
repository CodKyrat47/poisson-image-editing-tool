# Poisson Image Editing Tool

This professional tool provides an implementation of the **Poisson Image Editing** algorithm, as described in the seminal paper by **Pérez et al. (2003)**. It enables seamless image blending and local retouching by solving the Poisson equation with Dirichlet boundary conditions, ensuring that cloned objects or edited areas integrate naturally into the target background without visible seams or artifacts.

---

## Main Features & UI
The software features a modern, dark-themed interface built with **CustomTkinter**, designed for an intuitive and responsive user experience.

### UI Highlights:
- **Interactive Masking:** Draw custom polygonal masks directly on the source or destination images.
- **Real-time Preview:** Allows you to position and scale the source object precisely before applying the filter.
- **Source Scaling:** Interactively resize the source object to fit the destination context.
- **Responsive Layout:** Sidebar-based navigation for switching between editing modes.

---

## Applicable Modes

### 1. Cloning (Seamless Cloning)
- **Seamless:** The standard mode. It preserves the gradients of the source and adjusts the color to match the destination's boundary.
- **Mixed:** Uses the maximum gradient magnitude between the source and destination at every point. Perfect for adding text, logos, or semi-transparent effects like tattoos.
- **Monochrome:** Converts the source to grayscale, allowing the object to adopt the background color while maintaining its texture and shape.

### 2. Filters (Local Editing)
- **Flattening:** Simplifies the internal texture by removing small variations while preserving sharp edges, ideal for skin smoothing.
- **Illumination:** Modifies the local lighting by compressing gradients in the logarithmic domain, useful for relighting scenes.
- **Color Change:** Adjusts the RGB channels of the gradients locally to change the color of a specific area.
- **Tiling:** Creates seamless, repeatable textures by treating the selection with a toroidal topology.

---

## Requirements & Installation

1.  **Python 3.8+** is required.
2.  Install the necessary dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *Core dependencies include: `numpy`, `scipy`, `Pillow`, and `customtkinter`.*

---

## How to Launch

### Main Application
To start the editing tool, run:
```bash
python main.py
```

### Testing Tiling
Once you have generated a "tile" using the Tiling filter, you can verify its repeatability by running:
```bash
python test_tiling.py
```
This utility will display a 3x3 grid of your tile to ensure there are no visible seams at the borders.

---

## User Workflow

1.  **Select Mode:** Use the sidebar to choose between **Cloning** (for moving objects) and **Filter** (for local modifications).
2.  **Load Images:**
    - For **Cloning**, load both a "Source" (object to copy) and a "Destination" (background).
    - For **Filter**, load only the "Destination" image.
3.  **Define Mask:** Click on the image to place vertices for a polygon. **Double-click** to close the shape.
4.  **Position & Scale (Cloning only):** Drag the preview on the destination image to position the object. Use the slider in the sidebar to adjust its scale.
5.  **Select Algorithm:** Choose the specific mode from the dropdown menus.
6.  **Apply:** Click the **"APPLY"** button. The solver will process the image (this may take a few seconds for large masks).

---

## Academic Disclaimer
This project was developed for academic purposes as part of the **Computer Graphics** exam. It serves as a practical demonstration of gradient-domain image processing techniques.
