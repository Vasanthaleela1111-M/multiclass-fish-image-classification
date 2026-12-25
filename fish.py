
import os
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from huggingface_hub import hf_hub_download
# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fish Classification AI",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# MODEL CONFIGURATION
# ==================================================

MODEL_PATH = "resnet50_fish_classifier.h5"

class_names = [
    "Animal Fish",
    "Animal Fish Bass",
    "Black Sea Sprat",
    "Gilt Head Bream",
    "Horse Mackerel",
    "Red Mullet",
    "Red Sea Bream",
    "Sea Bass",
    "Shrimp",
    "Striped Red Mullet",
    "Trout"
]


# ==================================================
# LOAD CLASSIFICATION MODEL + UNKNOWN DETECTION
# ==================================================
HF_REPO_ID = "VasanthaleelaM/fish-classification-resnet50"

MODEL_FILENAME = "resnet50_fish_classifier.h5"
OOD_FILENAME = "fish_ood_reference.npz"


@st.cache_resource
def load_fish_assets():

    # Download ResNet50 model from Hugging Face
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME
    )

    # Download OOD reference file from Hugging Face
    ood_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=OOD_FILENAME
    )

    # Load ResNet50 model
    model = load_model(
        model_path,
        compile=False
    )

    feature_model = Model(
        inputs=model.inputs,
        outputs=model.layers[-1].input
    )

    # Load unknown detection reference
    reference = np.load(ood_path)

    reference_classes = reference["class_names"].tolist()

    expected_classes = [
        "animal fish",
        "animal fish bass",
        "fish sea_food black_sea_sprat",
        "fish sea_food gilt_head_bream",
        "fish sea_food hourse_mackerel",
        "fish sea_food red_mullet",
        "fish sea_food red_sea_bream",
        "fish sea_food sea_bass",
        "fish sea_food shrimp",
        "fish sea_food striped_red_mullet",
        "fish sea_food trout"
    ]

    if reference_classes != expected_classes:
        raise ValueError("OOD reference class order mismatch!")

    return (
        model,
        feature_model,
        reference["class_means"],
        reference["class_precisions"],
        reference["class_thresholds"]
    )


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("🐟 Fish Classification AI")

    st.caption("Deep Learning Based Fish Recognition")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "📘 Project Introduction",
            "🐟 Fish Image Classification",
            "📊 Model Comparison",
            "👩‍💻 Creator Info"
        ]
    )

    st.divider()

    st.caption("Powered by TensorFlow & ResNet50")


# ==================================================
# PAGE 1 - PROJECT INTRODUCTION
# ==================================================

if page == "📘 Project Introduction":

    st.title("🐟 Multiclass Fish Image Classification")

    st.subheader("AI-Powered Fish Recognition System")

    st.write("""
    An intelligent image classification application
    developed using Deep Learning and Transfer Learning.

    Upload a fish image and let the trained AI model
    identify its category and prediction confidence.
    """)

    st.divider()

    # QUICK STATISTICS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Fish Categories", "11")

    with col2:
        st.metric("Models Compared", "6")

    with col3:
        st.metric("Best Model", "ResNet50")

    with col4:
        st.metric("Test Accuracy", "99.84%")

    st.write("")

    # ABOUT PROJECT

    with st.container(border=True):

        st.subheader("📖 About the Project")

        st.write("""
        This project focuses on classifying fish images
        into multiple categories using Deep Learning.

        A CNN model is developed from scratch, and
        five pretrained architectures are experimented
        with using Transfer Learning.

        The models are evaluated using accuracy,
        precision, recall, F1-score and confusion matrix.

        ResNet50 is selected as the prediction model
        for this Streamlit application based on its
        test performance.
        """)

    st.write("")

    # MODEL INFORMATION

    st.subheader("🧠 Deep Learning Models")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("""
        **CNN**

        Custom Convolutional Neural Network
        trained from scratch.
        """)

    with col2:
        st.info("""
        **VGG16 & ResNet50**

        ImageNet pretrained architectures
        using Transfer Learning.
        """)

    with col3:
        st.info("""
        **MobileNet, InceptionV3 &
        EfficientNetB0**

        Pretrained architectures
        fine-tuned on fish images.
        """)

    # TECHNOLOGIES

    st.subheader("⚙️ Technologies Used")

    st.write("""
    - Python
    - TensorFlow and Keras
    - NumPy and Pandas
    - Pillow
    - Streamlit
    - Deep Learning
    - Transfer Learning
    - Image Preprocessing
    """)

    # WORKFLOW

    with st.expander("🔄 How the Application Works"):

        st.markdown("""
        **Step 1:** Upload a fish image.

        ⬇️

        **Step 2:** Resize the image to 224 × 224.

        ⬇️

        **Step 3:** Apply ResNet50 preprocessing.

        ⬇️

        **Step 4:** Predict the fish category.

        ⬇️

        **Step 5:** Display the predicted category
        and confidence score.
        """)


# ==================================================
# PAGE 2 - FISH IMAGE CLASSIFICATION
# ==================================================

elif page == "🐟 Fish Image Classification":

    st.title("🐟 Fish Image Classification")

    st.write(
        "Upload a fish image or capture an image "
        "to identify its category."
    )

    st.divider()

    try:
        (
            model,
            feature_model,
            class_means,
            class_precisions,
            class_thresholds
        ) = load_fish_assets()

        st.success("ResNet50 and Unknown Detection loaded successfully!")

    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

    # IMAGE INPUT

    tab1, tab2 = st.tabs(
        ["📁 Upload Image", "📷 Camera"]
    )

    with tab1:

        uploaded_file = st.file_uploader(
            "Upload a fish image",
            type=["jpg", "jpeg", "png"]
        )

    with tab2:

        camera_file = st.camera_input(
            "Capture a fish image"
        )

    image_file = None

    if uploaded_file is not None:

        image_file = uploaded_file

    elif camera_file is not None:

        image_file = camera_file

    
    # ==================================================
    # PREDICTION + UNKNOWN IMAGE DETECTION
    # ==================================================

    if image_file is not None:

        image = Image.open(image_file).convert("RGB")

        st.divider()

        # IMAGE PREPROCESSING

        resized_image = image.resize((224, 224))

        image_array = np.array(resized_image, dtype=np.float32)

        image_array = np.expand_dims(image_array, axis=0)

        image_array = preprocess_input(image_array)

        # PREDICTION AND FEATURE EXTRACTION

        with st.spinner("Analyzing uploaded image..."):

            probabilities = model.predict(
                image_array,
                verbose=0
            )[0]

            features = feature_model.predict(
                image_array,
                verbose=0
            )[0]

        # CALCULATE MAHALANOBIS DISTANCE

        distances = []

        for class_id in range(len(class_names)):

            difference = features - class_means[class_id]

            distance = np.sum(
                (difference @ class_precisions[class_id])
                * difference
            )

            distances.append(distance)

        distances = np.array(distances)

        # SELECT NEAREST CATEGORY

        predicted_index = int(np.argmin(distances))

        predicted_distance = float(distances[predicted_index])

        threshold = float(class_thresholds[predicted_index])

        # UNKNOWN DETECTION

        is_known = predicted_distance <= threshold

        # DISPLAY IMAGE

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                caption="Input Image",
                use_container_width=True
            )

        with col2:

            st.subheader("Prediction Result")

            if is_known:

                predicted_class = class_names[predicted_index]

                st.success(f"Fish Category: {predicted_class}")

                st.metric(
                    "ResNet50 Score",
                    f"{probabilities[predicted_index] * 100:.2f}%"
                )

                st.metric(
                    "Feature Distance",
                    f"{predicted_distance:.4f}"
                )

            else:

                st.error("Unknown / Unsupported Category")

                st.write(
                    "This image could not be confidently "
                    "matched to the 11 supported categories."
                )

                st.metric(
                    "Feature Distance",
                    f"{predicted_distance:.4f}"
                )

        # CATEGORY DISTANCE DETAILS

        with st.expander("View category analysis"):

            distance_df = pd.DataFrame({
                "Category": class_names,
                "Feature Distance": distances,
                "Rejection Threshold": class_thresholds,
                "ResNet50 Score (%)": probabilities * 100
            })

            distance_df = distance_df.sort_values(
                by="Feature Distance"
            )

            st.dataframe(
                distance_df,
                use_container_width=True,
                hide_index=True
            )


# ==================================================
# PAGE 3 - MODEL COMPARISON
# ==================================================

elif page == "📊 Model Comparison":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Comparison of six models using the same "
        "test dataset containing 3,197 images."
    )

    comparison_data = pd.DataFrame({

        "Model": [
            "CNN",
            "VGG16",
            "ResNet50",
            "MobileNet",
            "InceptionV3",
            "EfficientNetB0"
        ],

        "Accuracy (%)": [
            11.2606,
            98.7801,
            99.8436,
            99.7185,
            99.5308,
            99.7810
        ],

        "Precision (%)": [
            6.4554,
            98.7504,
            99.8446,
            99.7157,
            99.5350,
            99.7735
        ],

        "Recall (%)": [
            11.2606,
            98.7801,
            99.8436,
            99.7185,
            99.5308,
            99.7810
        ],

        "F1 Score (%)": [
            6.4896,
            98.7608,
            99.8325,
            99.7136,
            99.5250,
            99.7768
        ]
    })

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("🏆 Selected Prediction Model")

    st.success("ResNet50 - Test Accuracy: 99.84%")

    st.write("""
    ResNet50 achieved the highest test accuracy
    among the evaluated models and is selected
    for the fish image prediction application.

    Note: The CNN result is reported as measured.
    Its current saved model did not reproduce the
    earlier training accuracy and is not used
    for application predictions.
    """)

    st.subheader("📈 Model Accuracy")

    accuracy_chart = comparison_data[
        ["Model", "Accuracy (%)"]
    ].set_index("Model")

    st.bar_chart(accuracy_chart)


# ==================================================
# PAGE 4 - CREATOR INFORMATION
# ==================================================

elif page == "👩‍💻 Creator Info":

    st.title("👩‍💻 Creator Information")

    with st.container(border=True):

        st.subheader("Vasantha Leela M")

        st.write("""
        **Education:** B.E. Computer Science and Engineering

        **Institution:** Karpagam Academy of Higher Education

        ### Technical Skills

        - Python
        - Deep Learning
        - TensorFlow and Keras
        - Machine Learning
        - Computer Vision
        - Transfer Learning
        - Data Preprocessing
        - Streamlit
        - Model Evaluation

        ### Project Focus

        - Multiclass Image Classification
        - CNN Architectures
        - Transfer Learning
        - AI-Based Image Recognition
        - Deep Learning Applications
        """)

    st.success(
        "Building intelligent applications using "
        "Artificial Intelligence and Deep Learning."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Multiclass Fish Image Classification | "
    "Developed using TensorFlow, Keras and Streamlit"
)
