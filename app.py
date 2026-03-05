import streamlit as st
from ultralytics import YOLO
import PIL.Image
import numpy as np

# 1. Page Configuration
st.set_page_config(page_title="Skin Disease Detection", layout="centered")
st.title("Skin Disease Detection System")
st.write("Upload an image to detect skin conditions using YOLO11 Pose Estimation.")

# 2. Load the Model (ensure 'best.pt' is in the same folder)
@st.cache_resource
def load_model():
    try:
        return YOLO('best.pt')
    except Exception as e:
        st.error(f"Error loading model: {e}. Make sure 'best.pt' is in the project folder.")
        return None

model = load_model()

# 3. Sidebar settings for better detection
st.sidebar.header("Detection Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25)
st.sidebar.info("Lower the threshold if you don't see any results.")

# 4. File Uploader
uploaded_file = st.file_uploader("Upload an image of the affected area", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    # Open and display the original image
    img = PIL.Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_container_width=True)
    
    if model:
        with st.spinner('Analyzing...'):
            # Run Inference with user-defined confidence
            results = model(img, conf=conf_threshold)
            
            # 5. Process and Show Results
            for r in results:
                # Check if anything was detected
                if len(r.boxes) == 0:
                    st.warning(f"No diseases detected at {int(conf_threshold*100)}% confidence. Try lowering the threshold in the sidebar.")
                else:
                    st.success(f"Detected {len(r.boxes)} area(s) of interest!")
                    
                    # Generate the result image with boxes and keypoints
                    # .plot() returns a BGR numpy array
                    res_plotted = r.plot()
                    
                    # Convert BGR (OpenCV format) to RGB (Streamlit/PIL format)
                    res_rgb = PIL.Image.fromarray(res_plotted[..., ::-1])
                    
                    st.image(res_rgb, caption='Analysis Results (Pose & Detection)', use_container_width=True)
                    
                    # Optional: Show raw data in an expander
                    with st.expander("See Raw Detection Data"):
                        st.write(f"Classes found: {r.boxes.cls.tolist()}")
                        st.write(f"Confidence scores: {r.boxes.conf.tolist()}")