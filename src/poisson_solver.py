"""
Poisson Image Editing

This module solves the Poisson equation to blend images or apply local filters.
The logic is based on preserving the gradients (color variations) of the source
while forcing the edges to match those of the target image.
"""
import numpy as np
from scipy.sparse import csr_matrix, linalg
import gc

def solve_poisson(source, target, mask, offset, mode="seamless", **kwargs):
    """
    Main function that solves the Poisson linear system.
    
    Input:
    - source: ndarray (H, W, 3), image to take gradients from.
    - target: ndarray (H, W, 3), image to paste the object onto.
    - mask: ndarray (H, W), binary mask (values > 0 indicate the area to modify).
    - offset: tuple (dy, dx), offset of the object on the target.
    - mode: string, calculation mode ("seamless", "mixed", "monochrome", etc.).
    - **kwargs: extra parameters (e.g., 'color_factors' or 'illum_factor').

    Output:
    - final_img: ndarray (H, W, 3) type uint8, the resulting image.
    """
    
    # Bounding Box for computational efficiency
    crops = _extract_crops(source, target, mask, offset, mode)
    if crops is None: 
        return target
    s_crop, t_crop, m_crop, (oy_min, oy_max, ox_min, ox_max) = crops

    h, w = m_crop.shape
    # Number of pixels inside the mask
    num_pts = np.sum(m_crop)
    
    # Assign a unique number from 0 to N-1 to each pixel in the mask
    # This serves to map the 2D coordinates (y, x) to the 1D vector of the linear system Ax = b
    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[m_crop] = np.arange(num_pts, dtype=np.int32)
    y_pts, x_pts = np.where(m_crop)

    # Matrix A construction based on the shape of the mask
    A = _build_laplacian(h, w, idx_map, y_pts, x_pts, mode)

    use_iterative = num_pts > 100000
    print(f"[DEBUG] Unknown pixels: {num_pts} | Solver: {'ITERATIVE (CG)' if use_iterative else 'DIRECT (LU)'}")
    
    solver = None
    if not use_iterative:
        # Pre-calculates the LU decomposition of the matrix
        solver = linalg.factorized(A.tocsc())

    output_crop = t_crop.copy()

    # Logarithmic domain management for illumination mode
    s_work, t_work = s_crop, t_crop
    if mode == "illumination":
        # Limit values to avoid log(0) or numerical errors
        s_work = np.log(np.clip(s_crop, 1.0, 255.0))
        t_work = np.log(np.clip(t_crop, 1.0, 255.0))
        
        # Global alpha calculation: 0.2 * mean gradient magnitude
        gx = np.abs(np.diff(s_work, axis=1))
        gy = np.abs(np.diff(s_work, axis=0))
        kwargs['global_alphas'] = 0.2 * (np.mean(gx, axis=(0,1)) + np.mean(gy, axis=(0,1))) / 2.0

    for c in range(3):
        s_chan = _preprocess_source_channel(s_work[..., c], s_work, c, mode, kwargs)
        t_chan = t_work[..., c]

        if mode == "illumination":
            kwargs['current_alpha'] = kwargs['global_alphas'][c]

        b = _compute_rhs(s_chan, t_chan, s_work, t_work, h, w, idx_map, y_pts, x_pts, mode, c, kwargs)

        if use_iterative:
            # Conjugate Gradient method (iterative), does not load the dense matrix into memory
            x_sol, _ = linalg.cg(A, b, rtol=1e-4, maxiter=1000)
        else:
            # Direct method
            x_sol = solver(b)

        # Insert the solution into the output crop
        if mode == "illumination":
            # Invert the initially applied logarithm
            output_crop[m_crop, c] = np.exp(x_sol)
        else:
            output_crop[m_crop, c] = x_sol
            
        gc.collect() # Garbage Collector forces RAM cleaning for large images

    if mode == "tiling":
        # In tiling we directly return the modified rectangle
        return np.clip(output_crop, 0, 255).astype(np.uint8)
    
    final_img = target.copy()
    final_img[oy_min:oy_max+1, ox_min:ox_max+1] = np.clip(output_crop, 0, 255)
    return final_img.astype(np.uint8)

def _extract_crops(source, target, mask, offset, mode):
    """
    Crops the source, target, and mask images to the minimum necessary area.
    
    Input: original sources, offset, and mode.
    Output: crops (source_crop, target_crop, mask_crop) and coordinates in the target.
    """
    mask_indices = np.where(mask > 0)
    if mask_indices[0].size == 0: return None
    
    y_min, y_max = mask_indices[0].min(), mask_indices[0].max()
    x_min, x_max = mask_indices[1].min(), mask_indices[1].max()
    
    # Boolean mask crop (True/False)
    m_crop = (mask[y_min:y_max+1, x_min:x_max+1] > 0)
    s_crop = source[y_min:y_max+1, x_min:x_max+1].astype(np.float64)
    
    if mode == "tiling":
        # In tiling, the entire selected area is the mask
        return s_crop, s_crop.copy(), np.ones(m_crop.shape, dtype=bool), (y_min, y_max, x_min, x_max)
    
    # Target coordinate calculation taking edges into account
    ty_min, tx_min = y_min + offset[0], x_min + offset[1]
    th, tw = target.shape[:2]
    oy_min, oy_max = max(0, ty_min), min(th - 1, ty_min + m_crop.shape[0] - 1)
    ox_min, ox_max = max(0, tx_min), min(tw - 1, tx_min + m_crop.shape[1] - 1)
    
    if oy_min > oy_max or ox_min > ox_max: return None
    
    # If the target cut the edges, it equally cuts the source and the mask
    sy_s, sx_s = oy_min - ty_min, ox_min - tx_min
    ch, cw = (oy_max - oy_min + 1), (ox_max - ox_min + 1)
    
    return (s_crop[sy_s:sy_s+ch, sx_s:sx_s+cw], 
            target[oy_min:oy_max+1, ox_min:ox_max+1].astype(np.float64),
            m_crop[sy_s:sy_s+ch, sx_s:sx_s+cw],
            (oy_min, oy_max, ox_min, ox_max))

def _build_laplacian(h, w, idx_map, y_pts, x_pts, mode):
    """
    Builds the sparse matrix A (second-order discrete Laplacian operator).
    Uses CSR (Compressed Sparse Row) format for efficiency.
    """
    num_pts = len(y_pts)
    # rows, cols, data: lists to define the non-zero elements of the sparse matrix
    # Initialize the diagonal with 4.0 (each pixel compared with 4 neighbors)
    rows, cols, data = [np.arange(num_pts)], [np.arange(num_pts)], [np.full(num_pts, 4.0)]
    
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        if mode == "tiling":
            # Periodic boundary conditions
            ny, nx = (y_pts + dy) % h, (x_pts + dx) % w
            j = idx_map[ny, nx]
            # Fix pixel (0,0) as an anchor to make the system solvable
            rows.append(np.arange(num_pts)[1:])
            cols.append(j[1:])
            data.append(np.full(num_pts - 1, -1.0))
        else:
            # Dirichlet conditions
            ny, nx = y_pts + dy, x_pts + dx
            # Check if the neighbor is within crop limits
            in_bounds = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            j = np.full(num_pts, -1)
            j[in_bounds] = idx_map[ny[in_bounds], nx[in_bounds]]
            # Add -1 to the matrix only if the neighbor is also inside the mask
            valid_neighbor = (j != -1)
            rows.append(np.where(valid_neighbor)[0])
            cols.append(j[valid_neighbor])
            data.append(np.full(len(rows[-1]), -1.0))
            
    if mode == "tiling": 
        # The equation for the first pixel becomes f(0,0) = b(0,0)
        data[0][0] = 1.0 
        
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), 
                       shape=(num_pts, num_pts), dtype=np.float64)

def _preprocess_source_channel(sc, s_crop, c, mode, kwargs):
    """
    Applies global transformations to the source before calculating gradients.
    """
    if mode == "monochrome":
        # CCIR 601 formula for luminance: weights colors according to human sensitivity
        return 0.2989*s_crop[...,0] + 0.5870*s_crop[...,1] + 0.1140*s_crop[...,2]
    if mode == "color_change":
        # Multiplies gradients by specific factors
        factors = kwargs.get("color_factors", (1.5, 0.5, 0.5))
        return sc * factors[c]
    return sc

def _compute_rhs(sc, tc, s_full, t_full, h, w, idx_map, y_pts, x_pts, mode, c, kwargs):
    """
    Builds the b vector (Right Hand Side) of the system Ax = b.
    Contains the divergence of the guidance field and target boundary values.
    """
    num_pts = len(y_pts)
    b = np.zeros(num_pts, dtype=np.float64)
    if mode == "tiling": b[0] = sc[0, 0] # Fixed value for the anchor in tiling

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        # Guidance field
        v_pq = _get_v_pq(sc, tc, s_full, t_full, y_pts, x_pts, dy, dx, h, w, mode, c, kwargs)
        
        if mode == "tiling":
            b[1:] += v_pq[1:]
        else:
            b += v_pq
            # If a neighbor q is outside the mask, its value is known
            # Move the known value tc[q] to the right of the equal sign (in the b vector)
            ny, nx = y_pts + dy, x_pts + dx
            in_bounds = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            
            is_outside = np.ones(num_pts, dtype=bool)
            is_outside[in_bounds] = (idx_map[ny[in_bounds], nx[in_bounds]] == -1)
            
            if np.any(is_outside):
                # Clamp coordinates to avoid index errors at image boundaries
                ry, rx = np.clip(ny[is_outside], 0, h-1), np.clip(nx[is_outside], 0, w-1)
                b[is_outside] += tc[ry, rx]
            
    return b

def _get_v_pq(sc, tc, s_full, t_full, y_pts, x_pts, dy, dx, h, w, mode, c, kwargs):
    """
    Calculates the vector gradient v_pq between a pixel p and its neighbor q.
    This function defines the behavior of different modes (Mixed, Seamless, etc.).
    """
    ny, nx = y_pts + dy, x_pts + dx
    
    if mode == "tiling":
        return sc[y_pts, x_pts] - sc[ny % h, nx % w]

    # Source Gradient: v_pq = s_p - s_q
    in_bounds = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    sc_q = np.copy(sc[y_pts, x_pts]) # Default value if out of bounds
    sc_q[in_bounds] = sc[ny[in_bounds], nx[in_bounds]]
    grad_s = sc[y_pts, x_pts] - sc_q
    
    # Multi-channel sync
    if mode in ["mixed", "flattening"]:
        # Calculate full color gradient vector for source
        s_full_p = s_full[y_pts, x_pts]
        s_full_q = np.copy(s_full_p)
        s_full_q[in_bounds] = s_full[ny[in_bounds], nx[in_bounds]]
        grad_s_full = s_full_p - s_full_q
        
        if mode == "mixed":
            # Select the strongest color gradient magnitude
            t_full_p = t_full[y_pts, x_pts]
            t_full_q = np.copy(t_full_p)
            t_full_q[in_bounds] = t_full[ny[in_bounds], nx[in_bounds]]
            grad_t_full = t_full_p - t_full_q
            
            # Use squared magnitude (L2 norm squared) for efficiency: sum(delta_R^2 + delta_G^2 + delta_B^2)
            mag_s_sq = np.sum(grad_s_full**2, axis=-1)
            mag_t_sq = np.sum(grad_t_full**2, axis=-1)
            
            tc_q = np.copy(tc[y_pts, x_pts])
            tc_q[in_bounds] = tc[ny[in_bounds], nx[in_bounds]]
            grad_t = tc[y_pts, x_pts] - tc_q
            
            return np.where(mag_t_sq > mag_s_sq, grad_t, grad_s)
        
        elif mode == "flattening":
            # Synchronized thresholding: use the L2 norm of the full RGB gradient
            threshold = kwargs.get("flatten_threshold", 10.0)
            mag_s = np.sqrt(np.sum(grad_s_full**2, axis=-1))
            return np.where(mag_s < threshold, 0.0, grad_s)
    
    # Non-linear transformation for gamma compression
    elif mode == "illumination":
        alpha = kwargs.get('current_alpha', 0.1)
        # beta controls how much to "push" the light effect
        beta = kwargs.get('illum_factor', 1.5) * 0.2 / 1.5
        beta = np.clip(beta, 0.01, 0.9)
        
        return np.where(np.abs(grad_s) > 1e-5, 
                        (alpha**beta) * (np.abs(grad_s)**(1-beta)) * np.sign(grad_s), 
                        grad_s)
    
    # Seamless mode (default): v_pq = grad_s (copies original details)
    return grad_s
