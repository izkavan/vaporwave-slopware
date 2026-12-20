import cv2
import numpy as np

NAME = "PCA"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('map_0', 'combo', ['0', '1', '2'], 'Mapping for the first component.'), ('map_1', 'combo', ['0', '1', '2'], 'Mapping for the second component.'), ('map_2', 'combo', ['0', '1', '2'], 'Mapping for the third component.')]

def process(img_r, img_g, img_b, map_0=0, map_1=1, map_2=2):
    mapping = [int(map_0), int(map_1), int(map_2)]
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    h, w = gray_r.shape
    
    data = np.stack([gray_r.flatten(), gray_g.flatten(), gray_b.flatten()], axis=1)
    
    mean = np.mean(data, axis=0)
    data_centered = data - mean
    
    cov = np.cov(data_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    sort_idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sort_idx]
    
    pca_data = np.dot(data_centered, eigenvectors)
    
    pc1 = pca_data[:, 0]
    pc2 = pca_data[:, 1]
    pc3 = pca_data[:, 2]
    
    def norm_pc(pc):
        pc_min = np.min(pc)
        pc_max = np.max(pc)
        if pc_max == pc_min:
            return np.zeros_like(pc, dtype=np.uint8)
        return ((pc - pc_min) / (pc_max - pc_min) * 255).astype(np.uint8)
        
    pc1_norm = norm_pc(pc1).reshape(h, w)
    pc2_norm = norm_pc(pc2).reshape(h, w)
    pc3_norm = norm_pc(pc3).reshape(h, w)
    
    pcs = [pc1_norm, pc2_norm, pc3_norm]
    
    b = pcs[mapping[2]]
    g = pcs[mapping[1]]
    r = pcs[mapping[0]]
    
    return cv2.merge([b, g, r])