import os
import cv2
import subprocess
import shutil
import sys
import numpy as np
import concurrent.futures

CUR_DIR = os.getcwd()
OPENCV_BIN_PATH = CUR_DIR + "/cv_bins/" 
MODEL_NAME = "my_optimized_model"
TARGET_CLASS_ID = 0
FEATURE_TYPE = "LBP"
W, H = 48, 48
NUM_STAGES = 15
AUGMENT_DATA = True

IMG_DIR = "raw_data/"
POS_INPUT_DIR = IMG_DIR + "positives/"
NEG_INPUT_DIR = IMG_DIR + "negatives/"

BASE_DIR = f"data_{MODEL_NAME}"
POS_DIR = os.path.join(BASE_DIR, "pos")
NEG_DIR = os.path.join(BASE_DIR, "neg")
OUTPUT_DIR = os.path.join("models", MODEL_NAME)

def check_system():
    ext = ".exe" if os.name == 'nt' else ""
    create = os.path.join(OPENCV_BIN_PATH, "opencv_createsamples" + ext)
    train = os.path.join(OPENCV_BIN_PATH, "opencv_traincascade" + ext)

    if not os.path.exists(create) or not os.path.exists(train):
        print(f"CRITICAL ERROR: Binaries not found at {OPENCV_BIN_PATH}")
        sys.exit(1)

    if not os.path.exists(POS_INPUT_DIR) or not os.path.exists(NEG_INPUT_DIR):
        print("CRITICAL ERROR: Input folders missing.")
        print("   Create 'input_positives' and 'input_negatives'.")
        sys.exit(1)

def setup_workspace():
    if os.path.exists(BASE_DIR): shutil.rmtree(BASE_DIR)
    if os.path.exists(OUTPUT_DIR): shutil.rmtree(OUTPUT_DIR)
    os.makedirs(POS_DIR)
    os.makedirs(NEG_DIR)
    os.makedirs(OUTPUT_DIR)

def process_single_image(file_info):
    # Unpack arguments
    filename, pos_input_dir, base_dir, target_id, augment = file_info
    
    img_path = os.path.join(pos_input_dir, filename)
    txt_path = os.path.join(pos_input_dir, os.path.splitext(filename)[0] + ".txt")
    
    results = [] # List of strings to write to pos.info
    
    if os.path.exists(txt_path):
        img = cv2.imread(img_path)
        if img is None: return []
        h_img, w_img = img.shape[:2]
        
        try:
            with open(txt_path, 'r') as txt:
                lines = txt.readlines()
                
            for i, line in enumerate(lines):
                parts = line.split()
                if int(parts[0]) == target_id:
                    n_cx, n_cy, n_w, n_h = map(float, parts[1:])
                    
                    # Coordinate Math
                    w_box = int(n_w * w_img)
                    h_box = int(n_h * h_img)
                    x_box = int((n_cx * w_img) - (w_box/2))
                    y_box = int((n_cy * h_img) - (h_box/2))
                    
                    # Boundary Checks
                    x_box = max(0, x_box)
                    y_box = max(0, y_box)
                    w_box = min(w_box, w_img - x_box)
                    h_box = min(h_box, h_img - y_box)
                    
                    if w_box > 10 and h_box > 10:
                        crop = img[y_box:y_box+h_box, x_box:x_box+w_box]
                        
                        # Save Original
                        base_name = os.path.splitext(filename)[0]
                        unique_id = f"{base_name}_{i}"
                        
                        path_orig = os.path.join(base_dir, "pos", f"{unique_id}.jpg")
                        cv2.imwrite(path_orig, crop)
                        results.append(f"pos/{unique_id}.jpg 1 0 0 {w_box} {h_box}\n")
                        
                        if augment:
                            # Flip
                            crop_flip = cv2.flip(crop, 1)
                            path_flip = os.path.join(base_dir, "pos", f"{unique_id}_flip.jpg")
                            cv2.imwrite(path_flip, crop_flip)
                            results.append(f"pos/{unique_id}_flip.jpg 1 0 0 {w_box} {h_box}\n")
                            
                            # Rotate
                            (h, w) = crop.shape[:2]
                            center = (w // 2, h // 2)
                            for angle in [-15, 15]: 
                                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                                rotated = cv2.warpAffine(crop, M, (w, h))
                                path_rot = os.path.join(base_dir, "pos", f"{unique_id}_rot{angle}.jpg")
                                cv2.imwrite(path_rot, rotated)
                                results.append(f"pos/{unique_id}_rot{angle}.jpg 1 0 0 {w_box} {h_box}\n")
        except Exception:
            pass
            
    return results

def process_data():
    print("\n--- 1. Processing & Augmenting Data (Multithreaded) ---")
    
    valid_ext = ('.jpg', '.png', '.jpeg', '.bmp')
    files = [f for f in os.listdir(POS_INPUT_DIR) if f.lower().endswith(valid_ext)]
    
    # Prepare arguments for parallel execution
    tasks = [(f, POS_INPUT_DIR, BASE_DIR, TARGET_CLASS_ID, AUGMENT_DATA) for f in files]
    
    pos_count = 0
    
    # Open file once and write as results come in
    with open(os.path.join(BASE_DIR, "pos.info"), "w") as f_pos:
        # Use ProcessPoolExecutor for CPU-heavy image ops, or ThreadPool for I/O
        # ThreadPool is usually sufficient for OpenCV file I/O
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Map returns results in order
            for result_list in executor.map(process_single_image, tasks):
                for line in result_list:
                    f_pos.write(line)
                    pos_count += 1

    # Negative processing (Copying is fast, usually doesn't need heavy threading)
    neg_count = 0
    neg_files = [f for f in os.listdir(NEG_INPUT_DIR) if f.lower().endswith(valid_ext)]
    with open(os.path.join(BASE_DIR, "bg.txt"), "w") as f_neg:
        for file in neg_files:
            src = os.path.join(NEG_INPUT_DIR, file)
            dst_name = f"{neg_count}.jpg"
            dst_path = os.path.join(NEG_DIR, dst_name)
            shutil.copy(src, dst_path)
            f_neg.write(f"{os.path.abspath(dst_path)}\n")
            neg_count += 1
            
    print(f"Data Ready. Pos: {pos_count}, Neg: {neg_count}")
    return pos_count, neg_count


def train(p_count, n_count):
    print("\n--- 2. Building Vector File ---")
    create_exe = os.path.join(OPENCV_BIN_PATH, "opencv_createsamples")
    subprocess.run([
        create_exe,
        "-info", "pos.info", "-bg", "bg.txt", "-vec", "positives.vec",
        "-num", str(p_count), "-w", str(W), "-h", str(H)
    ], cwd=BASE_DIR, check=True)
    
    print("\n--- 3. Training Cascade ---")
    train_pos = int(p_count * 0.65)
    train_exe = os.path.join(OPENCV_BIN_PATH, "opencv_traincascade")
    if train_pos >= p_count:
        train_pos = p_count - 50 # Force buffer biar ga trobel
    
    cmd = [
        train_exe,
        "-data", os.path.abspath(OUTPUT_DIR),
        "-vec", os.path.abspath(os.path.join(BASE_DIR, "positives.vec")),
        "-bg", os.path.abspath(os.path.join(BASE_DIR, "bg.txt")),
        "-numPos", str(train_pos),
        "-numNeg", str(n_count),
        "-numStages", str(NUM_STAGES),
        "-w", str(W), "-h", str(H),
        "-featureType", FEATURE_TYPE,
        "-minHitRate", "0.995",
        "-maxFalseAlarmRate", "0.35",
        "-precalcValBufSize", "2048", # RAM usage (dalam MB)
        "-precalcIdxBufSize", "2048"
    ]
    
    print(f"Running training... (Est. time: 10-40 mins for LBP)")
    subprocess.run(cmd, check=True)
    print(f"\nDONE! Model is at: {OUTPUT_DIR}/cascade.xml")

if __name__ == "__main__":
    check_system()
    setup_workspace()
    p, n = process_data()
    
    if p < 50 or n < 100:
        print("ERROR: Not enough data. Need 50+ Pos and 100+ Neg.")
    else:
        train(p, n)
