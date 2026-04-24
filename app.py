import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image
import os
import urllib.request

st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="🚗", layout="centered")

st.title("🚗 Driver Drowsiness Detection System")
st.markdown("""
This application uses the latest **Google MediaPipe Tasks API** to detect driver fatigue in real-time.
It extracts over 50 specific facial "Blendshapes" to score exactly how closed your eyes and mouth are from 0% to 100%.

Please **upload an image** or **use your web camera** to test the system.
""")

# --- Model Download and Initialization ---
MODEL_PATH = 'face_landmarker.task'

@st.cache_resource
def load_detector():
    if not os.path.exists(MODEL_PATH):
        try:
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", 
                MODEL_PATH
            )
        except Exception as e:
            st.error(f"Failed to download model: {e}")
            return None
    
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1)
    
    return vision.FaceLandmarker.create_from_options(options)

detector = load_detector()

def extract_blendshape_score(blendshapes, shape_name):
    for category in blendshapes:
        if category.category_name == shape_name:
            return category.score
    return 0.0

def detect_drowsiness(image):
    if detector is None:
        return None, "Model failed to load", 0, 0, 0
        
    img_array = np.array(image)
    if len(img_array.shape) == 3 and img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    elif len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        
    # Create MediaPipe Image object
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_array)
    
    # Run Inference
    detection_result = detector.detect(mp_image)
    
    if not detection_result.face_blendshapes:
        return None, "No face detected", 0, 0, 0
        
    blendshapes = detection_result.face_blendshapes[0]
    
    # Extract AI scores for specific physical expressions (1.0 = fully closed/open, 0.0 = opposite)
    blink_left = extract_blendshape_score(blendshapes, "eyeBlinkLeft")
    blink_right = extract_blendshape_score(blendshapes, "eyeBlinkRight")
    jaw_open = extract_blendshape_score(blendshapes, "jawOpen")
    
    # 0.5 roughly means it's 50% closed. Let's set alert thresholds.
    EYE_CLOSED_THRESHOLD = 0.50
    JAW_OPEN_THRESHOLD = 0.50
    
    status = "Alert"
    issue = ""
    
    eyes_closed = blink_left > EYE_CLOSED_THRESHOLD and blink_right > EYE_CLOSED_THRESHOLD
    yawning = jaw_open > JAW_OPEN_THRESHOLD
    
    if eyes_closed and yawning:
        status = "Drowsy"
        issue = "Closed Eyes & Yawning"
    elif eyes_closed:
        status = "Drowsy"
        issue = "Closed Eyes"
    elif yawning:
        status = "Drowsy"
        issue = "Yawning"
        
    return status, issue, blink_left, blink_right, jaw_open

# --- UI Layout ---
st.sidebar.header("Inputs")
input_options = st.sidebar.radio("Choose Input Method", ("Camera", "Image Upload"))

image_file = None

if input_options == "Camera":
    image_file = st.camera_input("Take a picture")
else:
    image_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if image_file is not None:
    img = Image.open(image_file)
    st.image(img, caption="Source Image", use_container_width=True)
    
    if st.button("Predict Drowsiness Status"):
        with st.spinner("Analyzing facial blendshapes..."):
            status, issue, b_left, b_right, b_jaw = detect_drowsiness(img)
            
            if status is None:
                st.error("⚠️ No face was detected in the images. Please adjust the lighting or move clearly into frame.")
            else:
                st.subheader("Prediction Result:")
                if status == "Alert":
                    st.success("✅ You are alert. (No signs of fatigue detected)")
                else:
                    st.error(f"🚨 STAY ALERT! YOU'RE DOZING OFF! (Detected: **{issue}**)")
                    
                st.write("---")
                st.write("**AI Blendshape Scores (0.0 to 1.0):**")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Left Eye Closed", f"{b_left:.2f}", "Alert if > 0.5", delta_color="normal" if b_left < 0.5 else "inverse")
                col2.metric("Right Eye Closed", f"{b_right:.2f}", "Alert if > 0.5", delta_color="normal" if b_right < 0.5 else "inverse")
                col3.metric("Jaw Open (Yawn)", f"{b_jaw:.2f}", "Alert if > 0.5", delta_color="normal" if b_jaw < 0.5 else "inverse")
                
                st.info("The system uses Google MediaPipe Tasks API to map exact sub-muscle features called blendshapes directly from your face.")
