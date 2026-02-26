import cv2
import numpy as np
import os

def analyze_site_image(image_path, output_filename, upload_folder='static/uploads'):
    # Load the image
    img = cv2.imread(image_path)
    if img is None: 
        return {"error": "Image not found or unreadable"}, None

    # Dictionary to store all our extracted data
    site_data = {}
    total_pixels = img.shape[0] * img.shape[1]

    # --- 1. PREPROCESSING ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # --- 2. STRUCTURAL DAMAGE (Cracks & Fissures) ---
    edges = cv2.Canny(blur, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    
    crack_pixels = cv2.countNonZero(closed_edges)
    damage_ratio = (crack_pixels / total_pixels) * 100
    site_data['crack_damage_percentage'] = round(damage_ratio, 2)
    
    # Overlay cracks in RED (BGR format: [Blue, Green, Red])
    img[closed_edges == 255] = [0, 0, 255]

    # --- 3. SURFACE DISCOLORATION (Yellowing/Pollution) ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define HSV range for yellow/brown discoloration (common in marble/limestone decay)
    lower_yellow = np.array([15, 50, 50])
    upper_yellow = np.array([45, 255, 255])
    
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    yellow_pixels = cv2.countNonZero(yellow_mask)
    discoloration_ratio = (yellow_pixels / total_pixels) * 100
    site_data['discoloration_percentage'] = round(discoloration_ratio, 2)
    
    # Overlay discoloration in BLUE to distinguish from cracks
    img[yellow_mask == 255] = [255, 0, 0]

    # --- 4. SURFACE ROUGHNESS / WEATHERING ---
    # Calculates the variance of the Laplacian. Higher variance = more textured/rough.
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    site_data['weathering_roughness_score'] = round(variance, 2)

    # --- 5. SAVE & RETURN ---
    os.makedirs(upload_folder, exist_ok=True)
    output_path = os.path.join(upload_folder, 'analyzed_' + output_filename)
    cv2.imwrite(output_path, img)
    
    return site_data, output_path

# Example Usage:
# metrics, path = analyze_site_image('taj_mahal_sample.jpg', 'taj_result.jpg')
# print(metrics) 
# Output: {'crack_damage_percentage': 4.12, 'discoloration_percentage': 12.5, 'weathering_roughness_score': 850.2}