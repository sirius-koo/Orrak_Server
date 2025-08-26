# app.py
from flask import Flask, request, jsonify, send_from_directory
import os
import cv2
import mediapipe as mp
from flask_cors import CORS
import subprocess
import uuid

# ================== 폴더 설정 ==================
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# ================== Mediapipe 설정 ==================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ================== ffmpeg 경로 설정 ==================
FFMPEG_PATH = r'C:\ffmpeg-8.0-essentials_build\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe'  # 설치 경로 확인 후 수정

# ================== 영상 분석 함수 ==================
def analyze_video(video_path, result_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    temp_path = result_path.replace(".mp4", f"_cv_temp_{uuid.uuid4().hex}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))

    with mp_pose.Pose(static_image_mode=False,
                      model_complexity=1,
                      enable_segmentation=False,
                      min_detection_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            out.write(frame)

    cap.release()
    out.release()

    # ================== ffmpeg로 H.264 + AAC 변환 ==================
    ffmpeg_cmd = [
        FFMPEG_PATH,
        '-y',
        '-i', temp_path,
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-c:a', 'aac',
        '-b:a', '128k',
        result_path
    ]
    subprocess.run(ffmpeg_cmd, check=True)
    os.remove(temp_path)


# ================== API 라우트 ==================
@app.route('/analyze', methods=['POST'])
def analyze():
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400

    video_file = request.files['video']
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_file.filename)
    video_file.save(video_path)

    result_filename = f"result_{video_file.filename.split('.')[0]}.mp4"
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)

    try:
        analyze_video(video_path, result_path)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

    return jsonify({'result_video': f'/results/{result_filename}'})


@app.route('/results/<filename>')
def get_result(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename)

# ================== 서버 실행 ==================
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
