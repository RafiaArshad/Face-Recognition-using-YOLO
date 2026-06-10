import os
import cv2
import numpy as np
import joblib
import mediapipe as mp
import torch
import torchvision.transforms as T
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO

# ========== CONFIGURATION ==========
IMAGE_PATH                = "class.jpg"
YOLO_MODEL_PATH           = "yolov8m-face.pt"
EMBEDDINGS_FILE           = "cleaned_embeddings.npz"
KNN_MODEL_PATH            = "knn_all_recognition_k3_updated.pkl"
OUTPUT_IMAGE_PATH         = "output_recognized.jpg"

THRESHOLD_COSINE          = 0.66
KNN_CONFIDENCE_THRESHOLD  = 0.70
FACE_SIZE                 = (160, 160)

# ========== DEVICE SELECTION ==========
# If PyTorch sees a CUDA-capable GPU, use it; otherwise CPU
torch_device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"→ Using torch device: {torch_device}")

# ========== SETUP ==========
print("Loading models...")
model   = YOLO(YOLO_MODEL_PATH)         # YOLOv8 on GPU/CPU
resnet  = InceptionResnetV1(pretrained='vggface2').eval().to(torch_device)  # FaceNet on GPU/CPU
knn     = joblib.load(KNN_MODEL_PATH)                      # KNN always on CPU
to_tensor = T.ToTensor()

# ========== LOAD EMBEDDINGS ==========
def load_known_embeddings():
    data = np.load(EMBEDDINGS_FILE)
    return {name: data[name] for name in data.files}

known_embeddings = load_known_embeddings()

# ========== SIMILARITY METRICS ==========
def cosine_similarity(e1, e2):
    e1 = e1 / np.linalg.norm(e1)
    e2 = e2 / np.linalg.norm(e2)
    return float(np.dot(e1, e2))

def compare_cosine(embedding, known_embeddings):
    best_match, best_score = "Unknown", -1.0
    for name, embs in known_embeddings.items():
        for known_emb in embs:
            score = cosine_similarity(embedding, known_emb)
            if score > best_score:
                best_score = score
                best_match = name if score >= THRESHOLD_COSINE else "Unknown"
    return best_match, best_score

# ========== FACE ALIGNMENT (MediaPipe) ==========
mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(static_image_mode=True)

def align_face(image):
    rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None

    h, w = image.shape[:2]
    lm   = result.multi_face_landmarks[0].landmark
    left_eye  = np.array([lm[33].x * w, lm[33].y * h])
    right_eye = np.array([lm[263].x * w, lm[263].y * h])

    dx, dy = right_eye - left_eye
    angle  = np.degrees(np.arctan2(dy, dx))
    cx     = int((left_eye[0] + right_eye[0]) / 2)
    cy     = int((left_eye[1] + right_eye[1]) / 2)

    M       = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    aligned = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC)
    return aligned

# ========== MAIN PROCESS ==========
frame = cv2.imread(IMAGE_PATH)
if frame is None:
    raise FileNotFoundError(f"Could not read image {IMAGE_PATH}")

print("Detecting faces...")
results   = model(frame)
boxes     = results[0].boxes
num_faces = len(boxes)
print(f"Total faces detected: {num_faces}")

for box in boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    face_crop     = frame[y1:y2, x1:x2]
    if face_crop.size == 0:
        continue

    aligned = align_face(face_crop)
    if aligned is None:
        print(" → Alignment failed, skipping.")
        continue

    # Prepare for FaceNet
    face_rgb     = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, FACE_SIZE)

    # Create tensor & move to correct device
    tensor = to_tensor(face_resized).unsqueeze(0).to(torch_device)

    # Compute embedding on GPU/CPU
    with torch.no_grad():
        emb_t = resnet(tensor)                  # shape (1,512) on torch_device
    embedding = emb_t.cpu().numpy().flatten()    # bring back to CPU

    # Normalize for KNN
    emb_norm = embedding.reshape(1, -1)
    emb_norm /= np.linalg.norm(emb_norm, axis=1, keepdims=True)

    # KNN classification
    knn_pred = knn.predict(emb_norm)[0]
    knn_dist = knn.kneighbors(emb_norm, return_distance=True)[0][0][0]
    knn_conf = 1 - knn_dist

    if knn_conf >= KNN_CONFIDENCE_THRESHOLD:
        name, conf, method = knn_pred, knn_conf, 'knn'
    else:
        name, conf, method = (*compare_cosine(embedding, known_embeddings), 'cosine')

    print(f" → Recognized as: {name} ({conf:.2f}, {method})")

    # Draw results
    color = (0,255,0) if name!="Unknown" else (0,0,255)
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 3)
    label = f"{name} ({conf:.2f},{method})"
    cv2.putText(frame, label, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

# Annotate and save
cv2.putText(frame, f"Faces Detected: {num_faces}", (10,30),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255,0,0), 3)
cv2.imwrite(OUTPUT_IMAGE_PATH, frame)
print(f"Output saved to: {OUTPUT_IMAGE_PATH}")

cv2.imshow("Recognized Faces", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()


