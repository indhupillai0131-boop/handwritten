import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("digit_cnn_model.keras")

st.title("Handwritten Digit Recognition (Improved Preprocessing)")
st.write("Upload a handwritten digit (0–9).")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["png", "jpg", "jpeg", "webp"]
)

def preprocess_image(image):
    # Convert to grayscale
    img = image.convert("L")

    # Convert to numpy
    img_array = np.array(img)

    # Threshold
    img_array = (img_array > 128).astype(np.uint8)

    # Invert if background is white
    if np.mean(img_array) > 0.5:
        img_array = 1 - img_array

    # Find bounding box of digit
    coords = np.column_stack(np.where(img_array > 0))
    if coords.size == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = img_array[y_min:y_max+1, x_min:x_max+1]

    # Resize cropped digit to 20x20
    cropped_img = Image.fromarray((cropped * 255).astype(np.uint8))
    cropped_img = cropped_img.resize((20, 20))

    cropped_array = np.array(cropped_img) / 255.0

    # Create 28x28 padded image
    padded = np.zeros((28, 28))
    padded[4:24, 4:24] = cropped_array

    # Reshape for CNN
    padded = padded.reshape(1, 28, 28, 1)

    return padded

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    processed = preprocess_image(image)

    if processed is None:
        st.error("No digit detected.")
    else:
        st.image(processed.reshape(28, 28),
                 caption="Processed Image (Model Input)",
                 width=150)

        prediction = model.predict(processed)
        predicted_digit = np.argmax(prediction)
        confidence = float(np.max(prediction))

        st.subheader(f"Predicted Digit: {predicted_digit}")
        st.write(f"Confidence: {confidence:.4f}")

        st.subheader("Prediction Probabilities")
        st.bar_chart(prediction[0])
