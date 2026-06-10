import os
import cv2
import joblib
import numpy as np
import pandas as pd
import pytz
import time
from datetime import datetime, timedelta
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.preprocessing import normalize
from ultralytics import YOLO


# Load models
print("Loading models...")

try:
    model = YOLO("yolov8m-face.pt")
    print("YOLOv8 model loaded successfully.")
except Exception as e:
    print(f"Error loading YOLOv8 model: {e}")

try:
    mtcnn = MTCNN(keep_all=True)
    resnet = InceptionResnetV1(pretrained='vggface2').eval()
    print("MTCNN and InceptionResnetV1 models loaded successfully.")
except Exception as e:
    print(f"Error loading MTCNN/InceptionResnetV1: {e}")

try:
    knn = joblib.load("knn_all_recognition_k3_updated.pkl")
    print("KNN model loaded successfully")
except Exception as e:
    print(f"Error loading KNN model: {e}")

# Load known embeddings
def load_known_embeddings():
    try:
        data = np.load('cleaned_embeddings.npz')
        known_embeddings = {name: data[name] for name in data.files}
        print("Known embeddings loaded successfully.")
    except Exception as e:
        known_embeddings = {}
        print(f"Error loading known embeddings: {e}")
    return known_embeddings

known_embeddings = load_known_embeddings()

# Load student info
try:
    student_info_df = pd.read_csv("Face_Recognition_students_data with sections.csv")
    print("Student info loaded successfully.")
except Exception as e:
    print(f"Error loading student info: {e}")
    student_info_df = pd.DataFrame()

# Setup directories
pakistan_tz = pytz.timezone('Asia/Karachi')
session_start_time = datetime.now(pakistan_tz)
session_folder = session_start_time.strftime("%Y-%m-%d_%H-%M-%S")
os.makedirs(session_folder, exist_ok=True)

os.makedirs(os.path.join(session_folder, "recognized"), exist_ok=True)
os.makedirs(os.path.join(session_folder, "unrecognized"), exist_ok=True)

attendance = {}
unrecognized_data = {'start_time': None, 'total_time': timedelta(), 'count': 0}
max_face_count = 0
grace_period = timedelta(seconds=10)

def cosine_similarity(embedding1, embedding2):
    embedding1_norm = embedding1 / np.linalg.norm(embedding1)
    embedding2_norm = embedding2 / np.linalg.norm(embedding2)
    return np.dot(embedding1_norm, embedding2_norm)

def compare_cosine(embedding, known_embeddings, threshold=0.72):
    best_match = "Unknown"
    best_similarity = -1
    for name, known_embs in known_embeddings.items():
        for known_emb in known_embs:
            similarity = cosine_similarity(embedding, known_emb)

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name if similarity > threshold else "Unknown"
    return best_match, best_similarity

def predict_knn(embedding, threshold=0.7):
    try:
        embedding_norm = normalize(embedding.reshape(1, -1), norm='l2')
        prediction = knn.predict(embedding_norm)[0]
        distances = knn.kneighbors(embedding_norm, return_distance=True)[0][0][0]
        confidence = 1 - distances

        if confidence > threshold:
            return prediction, confidence, "knn"

        cosine_match, cosine_score = compare_cosine(embedding, known_embeddings)
        if cosine_score > 0.7:
            return cosine_match, cosine_score, "cosine"

        return "Unknown", 0.0, "none"
    except Exception as e:
        print(f"Recognition error: {e}")
        return "Unknown", 0.0, "error"

# Initialize camera
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Could not open video device")

print("Starting face recognition...")

frame_count = 0
fps_start_time = time.time()

try:
    while True:
        if frame_count % 50 == 0:
            cv2.waitKey(1)

        ret, frame = cap.read()
        if not ret:
            print("Frame read error")
            break

        frame_count += 1

        results = model(frame)
        boxes = results[0].boxes
        face_count = len(boxes)
        max_face_count = max(max_face_count, face_count)
        current_time = datetime.now(pakistan_tz)

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            if y2 <= y1 or x2 <= x1 or y1 < 0 or x1 < 0:
                continue

            face = frame[y1:y2, x1:x2]
            try:
                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face_tensor = mtcnn(face_rgb)

                if face_tensor is not None:
                    embedding = resnet(face_tensor).detach().cpu().numpy().flatten()
                    name, confidence, method = predict_knn(embedding)

                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    text = f"{name} ({confidence:.2f})"   # via {method}
                    cv2.putText(frame, text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

                    if name != "Unknown":
                        if name not in attendance:
                            attendance[name] = {
                                'start_time': current_time,
                                'total_time': timedelta(),
                                'last_seen': current_time,
                                'image_saved': False,
                                'method': method
                            }

                        time_since_last_seen = current_time - attendance[name]['last_seen']
                        if time_since_last_seen <= grace_period:
                            attendance[name]['total_time'] += time_since_last_seen
                        attendance[name]['last_seen'] = current_time

                        if not attendance[name]['image_saved']:
                            img_path = os.path.join(session_folder, "recognized", f"{name}.jpg")
                            cv2.imwrite(img_path, face)
                            attendance[name]['image_saved'] = True
                    else:
                        if unrecognized_data['start_time'] is None:
                            unrecognized_data['start_time'] = current_time
                            unrecognized_data['count'] += 1
                            img_path = os.path.join(session_folder, "unrecognized",
                                                    f"unknown_{current_time.strftime('%H%M%S')}.jpg")
                            cv2.imwrite(img_path, face)

                        else:
                            unrecognized_data['total_time'] += current_time - unrecognized_data['start_time']
                            unrecognized_data['start_time'] = current_time
            except Exception as e:
                print(f"Face processing error: {e}")
                continue

        # === Show FPS and face count ===
        fps_end_time = time.time()
        time_diff = fps_end_time - fps_start_time

        if time_diff == 0:
            fps = 0.0
        else:
            fps = frame_count / time_diff

        cv2.putText(frame, f"Faces Detected: {face_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)

        # Show frame
        display_frame = cv2.resize(frame, (640, 480))
        cv2.imshow('Attendance System', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"System error: {e}")

finally:
    cap.release()
    cv2.destroyAllWindows()

    session_end_time = datetime.now(pakistan_tz)
    for name, data in attendance.items():
        time_since_last_seen = session_end_time - data['last_seen']

        if time_since_last_seen <= grace_period:
            data['total_time'] += time_since_last_seen

    if unrecognized_data['start_time'] is not None:
        unrecognized_data['total_time'] += session_end_time - unrecognized_data['start_time']

    attendance_list = []

    session_duration_seconds = (session_end_time - session_start_time).total_seconds()
    required_seconds = session_duration_seconds * 0.65  # 65% of total session

    for name, data in attendance.items():
        total_seconds = data['total_time'].total_seconds()
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)

        if total_seconds <= 25:
            print(f"Skipping {name}, total time {total_seconds} <=20s")
            continue

        student_info_df = student_info_df.dropna(subset=['Registration Id'])
        student_info_df['Registration Id'] = student_info_df['Registration Id'].astype(float).astype(int).astype(str)

        name = str(int(float(name)))

        # Marking attendance of student of present in 65% time of total session duration
        status = "Present" if total_seconds >= required_seconds else "Absent"
        percentage = round((total_seconds / session_duration_seconds) * 100, 2)

        student_row = student_info_df[student_info_df['Registration Id'] == name]

        if not student_row.empty:
            student_data = student_row.iloc[0].to_dict()

        else:
            student_data = {
                'Registration Id': name,
                'Name': 'Unknown',
                'Semester': 'Unknown',
                'Section': 'Unknown'
            }

        attendance_list.append({
            'Registration Id': name,
            'Name': student_data['Name'],
            'Semester': student_data['Semester'],
            'Section': student_data['Section'],
            'Total Time': f"{hours}h {minutes}m {seconds}s",
            'First Seen': data['start_time'].strftime('%H:%M:%S'),
            'Last Seen': data['last_seen'].strftime('%H:%M:%S'),
            'Recognition Method': data['method'],
            'Attendance %': f"{percentage}%",
            'Status': status
        })

    pd.DataFrame(attendance_list).to_csv(
        os.path.join(session_folder, "attendance.csv"), index=False)

    session_info = {
        'Start Time': [session_start_time.strftime('%Y-%m-%d %H:%M:%S')],
        'End Time': [session_end_time.strftime('%Y-%m-%d %H:%M:%S')],
        'Duration (min)': [(session_end_time - session_start_time).total_seconds() / 60],
        'Max Faces Detected': [max_face_count]
    }

    pd.DataFrame(session_info).to_csv(
        os.path.join(session_folder, "session_info.csv"), index=False)

    print(f"Session saved to {session_folder}")
