import streamlit as st
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import io
from sklearn.cluster import KMeans

# -------------------- PAGE CONFIG --------------------
# Set page title and layout
st.set_page_config(page_title="Water Analyzer", layout="wide")

# -------------------- TITLE --------------------
# Main heading
st.markdown("<h1 style='text-align: center; color: blue;'>🌊 Water vs Land Analyzer (AI Powered)</h1>", unsafe_allow_html=True)

# Description
st.write("Analyze satellite images using **Basic + AI (KMeans) segmentation**")

# -------------------- MODE SELECTION --------------------
# User chooses between Basic and AI
mode = st.radio("Select Mode:", ["AI Mode (KMeans)", "Basic Mode"])

# -------------------- SIDEBAR --------------------
# Information panel
st.sidebar.header("📘 Project Info")
st.sidebar.write("""
🔹 Dual Mode System:
- Basic (Color-based)
- AI (KMeans clustering)

🔹 Features:
- Segmentation
- Visualization
- Insights
- Download output
""")

# -------------------- FILE UPLOAD --------------------
# Upload image
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

# Warning if no image
if uploaded_file is None:
    st.warning("⚠️ Please upload a satellite image")

# If image uploaded
if uploaded_file:
    with st.spinner("Processing image..."):  # Loading animation
        
        # -------------------- LOAD IMAGE --------------------
        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        # -------------------- QUALITY CHECK --------------------
        # Check if image is too dark
        if img_array.mean() < 50:
            st.warning("⚠️ Image too dark, results may be inaccurate")

        # -------------------- SEGMENTATION --------------------
        if mode == "Basic Mode":
            # BASIC METHOD: Compare blue vs green
            blue = img_array[:, :, 2]
            green = img_array[:, :, 1]

            water_mask = blue > green   # water pixels
            land_mask = ~water_mask     # land pixels

        else:
            # AI METHOD: KMeans clustering

            # Resize image to reduce computation
            small_img = image.resize((100, 100))
            small_array = np.array(small_img)

            # Flatten pixels
            pixels = small_array.reshape(-1, 3)

            # Apply KMeans clustering
            kmeans = KMeans(n_clusters=2, random_state=0)
            kmeans.fit(pixels)

            labels = kmeans.labels_
            segmented_small = labels.reshape(100, 100)

            # Resize back to original size
            segmented_full = Image.fromarray(segmented_small.astype('uint8')).resize(
                (img_array.shape[1], img_array.shape[0])
            )
            segmented_full = np.array(segmented_full)

            # Decide which cluster is water
            cluster0_mean = np.mean(pixels[labels == 0])
            cluster1_mean = np.mean(pixels[labels == 1])

            if cluster0_mean < cluster1_mean:
                water_mask = segmented_full == 0
            else:
                water_mask = segmented_full == 1

            land_mask = ~water_mask

        # -------------------- CALCULATIONS --------------------
        # Count pixels
        water_area = np.sum(water_mask)
        land_area = np.sum(land_mask)
        total = water_area + land_area

        # Calculate percentages
        water_percent = (water_area / total) * 100
        land_percent = (land_area / total) * 100

        # -------------------- SEGMENTED IMAGE --------------------
        # Create colored output image
        segmented = np.zeros_like(img_array)

        segmented[water_mask] = [0, 0, 255]   # Blue = Water
        segmented[land_mask] = [0, 255, 0]    # Green = Land

        # -------------------- SIDE BY SIDE DISPLAY --------------------
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📸 Original Image")
            st.image(image, use_column_width=True)

        with col2:
            st.subheader("🧠 Segmented Image")
            st.image(segmented, use_column_width=True)

        st.divider()

        # -------------------- RESULTS --------------------
        col1, col2 = st.columns(2)

        with col1:
            st.metric("🌊 Water %", f"{water_percent:.2f}%")

        with col2:
            st.metric("🌍 Land %", f"{land_percent:.2f}%")

        # -------------------- INSIGHTS --------------------
        st.subheader("🧠 Insights")

        if water_percent > 60:
            st.write("🌊 Water-dominant region (coastal/ocean)")
        elif land_percent > 60:
            st.write("🌍 Land-dominant region (urban/rural)")
        else:
            st.write("⚖️ Balanced region")

        # -------------------- PIE CHART --------------------
        fig, ax = plt.subplots()
        ax.pie(
            [water_percent, land_percent],
            labels=["Water 🌊", "Land 🌍"],
            autopct="%1.1f%%"
        )
        st.pyplot(fig)

        # -------------------- HISTOGRAM --------------------
        st.subheader("📈 Color Distribution")

        fig2, ax2 = plt.subplots()
        ax2.hist(img_array.flatten(), bins=50)
        st.pyplot(fig2)

        # -------------------- DOWNLOAD --------------------
        buffer = io.BytesIO()
        Image.fromarray(segmented).save(buffer, format="PNG")

        st.download_button(
            label="⬇️ Download Segmented Image",
            data=buffer.getvalue(),
            file_name="segmented.png",
            mime="image/png"
        )

# -------------------- FOOTER --------------------
st.markdown("---")

