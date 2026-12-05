import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = "./Models/best.pt" #Can be replaced with any other segmentation model

# Supported file extensions
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv"]

st.set_page_config(
   page_title = "Semantic Segmentation Demo",
   layout="wide"
)

st.title("Semantic Segmentation Demo")
st.write(
   "Upload an image or video to view the original and segmented versions "
   "side by side."
)

#Locate and load the model
@st.cache_resource
def load_model():
   return YOLO(MODEL_PATH)

if not os.path.exists(MODEL_PATH):

   st.error(f"Could not find the model checkpoint: {MODEL_PATH}")
   st.stop()

model = load_model()

#Prompt the user to uload their selected image
uploaded_file = st.file_uploader(
   "Choose an image or video",
   type = IMAGE_TYPES + VIDEO_TYPES
)

if uploaded_file is None:
   st.info("Upload a file to begin.")
   st.stop()

file_extension = uploaded_file.name.lower().split(".")[-1]

if file_extension in IMAGE_TYPES:
   # Read the iploaded image
   original_image = Image.open(uploaded_file).convert("RGB")
   original_array = np.array(original_image)

   # Run inference
   with st.spinner("Running segmentation..."):
      results = model.predict(
         source=original_array,
         conf=0.25,
         verbose=False
      )

   # result.plot() returns a BGR OpenCV image
   # BGR = RGB backwords, simply reverses the array index orders
   annotated_bgr = results[0].plot()
   annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

   st.subheader("Image Resutls")

   original_column, result_column = st.columns(2)

   with original_column:
      st.markdown("### Original")
      st.image(original_image, width="stretch")
   with result_column:
      st.markdown("### Segmented")
      st.image(annotated_rgb, use_container_width=True)
else:
   # Save the uploaded video to a temporary file because OpenCV
   # Processes videos through file pahts.
   input_suffix = f".{file_extension}"

   with tempfile.NamedTemporaryFile(
      delete=False,
      suffix=input_suffix
   ) as input_file:
      input_file.write(uploaded_file.getvalue())
      input_video_path = input_file.name

   output_video_path = tempfile.NamedTemporaryFile(
      delete=False,
      suffix=".mp4"
   ).name

   video_capture = cv2.VideoCapture(input_video_path)

   if not video_capture.isOpened():
      st.error("Could not open the uploaded video")

   #Collect data about the video
   frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
   frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
   fps = video_capture.get(cv2.CAP_PROP_FPS)

   if fps <= 0:
      fps = 30

   total_frames = int(
      video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
   )

   # The original and segmented frames are placed side by side,
   #  so the output is twice as wide
   output_width = frame_width * 2

   video_writer = cv2.VideoWriter(
      output_video_path,
      cv2.VideoWriter_fourcc(*"mp4v"),
      fps,
      (output_width, frame_height)
   )

   #As frames are loaded update the progress bar
   progress_bar = st.progress(0)
   frame_number = 0

   with st.spinner("Processing video..."):
      while True:
         success, frame = video_capture.read()
         if not success:
            break

         #After capturing the frame run the model on it
         result = model.predict(
            source=frame,
            conf=0.25,
            verbose=False
         )[0]

         #Annotated frame returned in BGR format
         segmented_frame = result.plot()

         # Make sure both frames have identical dimensions
         segmented_frame = cv2.resize(
            segmented_frame,
            (frame_height, frame_width)
         )

         side_by_side = np.hstack(
            (frame, segmented_frame)
         )

         video_writer.write(side_by_side) #Finally add the processed frame to the new video

         frmme_number+=1

         #Update the progress par
         if total_frames > 0:
            progress_bar.progress(
               min(frame_number / total_frames, 1.0)
            )

   video_capture.release()
   video_writer.release()

   #Display the output to the user
   st.subheader("Video Results")

   original_column, result_column = st.columns(2)

   with original_column:
      st.markdown("### Original")
      st.video(uploaded_file.getvalue())

   with result_column:
      st.markdown("### Original + Segmentation")
      with open(output_video_path, "rb") as output_file:
         st.video(output_file.read())


   #Give the option to download the generated file
   with open(output_video_path, "rb") as output_file:
      st.download_button(
         label="Download Side-by-Side Video",
         data=output_file.read(),
         file_name="segmentation_result.mp4",
         mime="video/mp4"
      )

