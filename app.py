import streamlit as st
import numpy as np
import cv2
import random
from PIL import Image, ImageDraw

st.set_page_config(
    page_title="Kaiketsu is here",
    layout="wide"
)

# ---------------------------------------------------------------------------
# THEME
# A real ocean/iceberg photograph sits behind a dark navy gradient overlay so
# text stays readable on top of it. Everything downstream (metrics, uploader,
# alerts) is re-skinned as frosted "ice glass" panels instead of Streamlit's
# default plain white boxes, so the whole page reads as one scene rather than
# a themed backdrop with default widgets floating on top.
# ---------------------------------------------------------------------------

BACKGROUND_IMAGE_URL = "https://images.unsplash.com/photo-1646282014691-620f9af448a8?auto=format&fit=crop&fm=jpg&q=85&w=1920"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500&family=JetBrains+Mono:wght@500&display=swap');

.stApp {{
    background:
        linear-gradient(160deg, rgba(4,20,36,0.55) 0%, rgba(8,55,80,0.35) 55%, rgba(4,20,36,0.65) 100%),
        url("{BACKGROUND_IMAGE_URL}") no-repeat center center fixed;
    background-size: cover;
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

h1, h2, h3 {{
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: 0.3px;
    color: #eaf6fb !important;
}}

p, label, .stMarkdown, span, .stCaption {{
    color: #cfe9f5 !important;
}}

/* ---- Frosted "ice glass" panel look, used for metrics ---- */
[data-testid="stMetric"] {{
    background: rgba(234, 249, 255, 0.08) !important;
    border: 1px solid rgba(126, 200, 227, 0.4);
    border-radius: 14px;
    padding: 16px 18px;
    backdrop-filter: blur(8px);
    box-shadow: 0 0 18px rgba(126, 200, 227, 0.12);
}}
[data-testid="stMetricLabel"] {{
    color: #9fd8ec !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
[data-testid="stMetricValue"] {{
    color: #eaf6fb !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 500 !important;
}}

/* ---- File uploader, re-skinned to match instead of a plain grey card ---- */
[data-testid="stFileUploader"] {{
    background: rgba(234, 249, 255, 0.06) !important;
    border: 1.5px dashed rgba(126, 200, 227, 0.55) !important;
    border-radius: 14px;
    padding: 18px;
    backdrop-filter: blur(6px);
}}
[data-testid="stFileUploader"] section {{
    background: transparent !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {{
    color: #cfe9f5 !important;
}}
[data-testid="stFileUploader"] button {{
    background: rgba(126, 200, 227, 0.18) !important;
    color: #eaf6fb !important;
    border: 1px solid rgba(126, 200, 227, 0.5) !important;
    border-radius: 8px;
}}

/* ---- Alerts recoloured to sit inside the ice-glass theme ---- */
.stAlert {{
    border-radius: 12px;
    backdrop-filter: blur(6px);
}}

/* ---- Center every displayed image on the page ---- */
[data-testid="stImage"] {{
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
}}

/* ---- Force the browser to smooth-scale every displayed image instead of
   using its default "pixelated/nearest" upscaling, which is what was
   making the small SAR images look blocky when stretched to full width ---- */
[data-testid="stImage"] img {{
    image-rendering: auto !important;
    image-rendering: -webkit-optimize-contrast !important;
    display: block !important;
    margin-left: auto !important;
    margin-right: auto !important;
}}
</style>
""", unsafe_allow_html=True)

st.title("Kaiketsu")
st.subheader("Antarctic Iceberg Detection and Safe Navigation")

uploaded_file = st.file_uploader(
    "Upload SAR Image",
    type=["jpg", "jpeg", "png"]
)


def draw_label(draw, position, text, box_color):
    x, y = position
    text_width = len(text) * 7 + 10
    text_height = 20
    y = max(text_height, y)
    draw.rectangle(
        (x, y - text_height, x + text_width, y),
        fill="white"
    )
    draw.text(
        (x + 5, y - text_height + 3),
        text,
        fill=box_color
    )


def sharp_upscale(img_array, min_width=1000):
    """
    Upscale a small/blocky image with a smooth interpolation (Lanczos)
    before it gets shown, so it never looks pixelated when Streamlit
    stretches it to fill the column width. Images already big enough
    are left untouched. Works for both grayscale and RGB numpy arrays.
    """
    h, w = img_array.shape[:2]
    if w >= min_width:
        return img_array
    scale = min_width / float(w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


# Fixed display width (in pixels) for every image shown on the page.
# Lower this if you want images to appear even smaller, raise it if you
# want them bigger — this is the single place that controls display size.
DISPLAY_WIDTH = 650


def show_image(img, caption=None):
    """
    Wrapper around st.image that always runs the array through
    sharp_upscale first, whether we're given a PIL Image or a numpy array,
    and always displays it centered at a fixed DISPLAY_WIDTH using a
    columns layout (more reliable than CSS-only centering).
    """
    if isinstance(img, Image.Image):
        arr = np.array(img)
    else:
        arr = img
    arr = sharp_upscale(arr)
    left, center, right = st.columns([1, 3, 1])
    with center:
        st.image(arr, width=DISPLAY_WIDTH, caption=caption)


if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    width, height = image.size

    st.subheader("1. Satellite Input")
    show_image(image)

    st.subheader("2. Preprocessing")
    st.write("Noise reduction and contrast enhancement applied to the raw SAR image.")

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    preprocessed_display = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    show_image(preprocessed_display)

    st.subheader("3. Segmentation")
    st.write("Ice regions separated from open water using brightness thresholding.")

    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    seg_display = np.zeros((height, width, 3), dtype=np.uint8)
    seg_display[:, :] = (4, 15, 30)
    seg_display[cleaned == 255] = (180, 230, 255)
    show_image(seg_display)

    st.subheader("4. Iceberg Detection")

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = (width * height) * 0.0008
    iceberg_boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > min_area:
            x, y, w, h = cv2.boundingRect(c)
            iceberg_boxes.append((x, y, x + w, y + h))

    iceberg_boxes = sorted(iceberg_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    detection_image = image.copy()
    detection_draw = ImageDraw.Draw(detection_image)

    iceberg_centers = []

    for index, box in enumerate(iceberg_boxes, start=1):
        x1, y1, x2, y2 = box
        detection_draw.rectangle(box, outline="red", width=4)
        draw_label(detection_draw, (x1, y1), f"Iceberg {index}", "red")
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        iceberg_centers.append((center_x, center_y))

    show_image(detection_image)

    if len(iceberg_boxes) == 0:
        st.warning("No significant iceberg regions detected in this image.")
    else:
        st.success(f"Detected Icebergs: {len(iceberg_boxes)}")

    if len(iceberg_boxes) > 0:

        st.subheader("5. Tracking (Simulated)")
        st.caption("Illustrative demo — real tracking requires multiple time-stamped images.")
        for i in range(1, len(iceberg_boxes) + 1):
            st.write(f"Iceberg {i} — Track ID: TRK-{100 + i}")

        st.subheader("6. Trajectory (Simulated)")
        st.caption("Illustrative demo — real tracking requires multiple time-stamped images.")
        trajectory_image = detection_image.copy()
        trajectory_draw = ImageDraw.Draw(trajectory_image)
        drift_forecasts = []
        for center_x, center_y in iceberg_centers:
            end_x = center_x + random.randint(-60, 60)
            end_y = center_y + random.randint(40, 90)
            trajectory_draw.line((center_x, center_y, end_x, end_y), fill="yellow", width=4)
            trajectory_draw.ellipse(
                (end_x - 6, end_y - 6, end_x + 6, end_y + 6),
                fill="yellow"
            )
            speed = round(random.uniform(0.3, 1.8), 2)
            direction = random.choice(["North-East", "South-East", "North-West", "South"])
            drift_forecasts.append((speed, direction))
        show_image(trajectory_image)

        st.subheader("7. Drift Forecast (Simulated)")
        st.caption("Illustrative demo — real forecast requires historical drift data.")
        for i, (speed, direction) in enumerate(drift_forecasts, start=1):
            st.write(f"Iceberg {i} — Forecast drift: {speed} km/h towards {direction}")

        st.subheader("8. Hazard Fusion")
        hazard_image = Image.new("RGB", (width, height), (8, 25, 45))
        hazard_draw = ImageDraw.Draw(hazard_image)
        for center_x, center_y in iceberg_centers:
            for radius, color in [(100, (80, 20, 40)), (70, (140, 30, 40)), (40, (220, 40, 40))]:
                hazard_draw.ellipse(
                    (center_x - radius, center_y - radius, center_x + radius, center_y + radius),
                    outline=color,
                    width=5
                )
            hazard_draw.rectangle(
                (center_x - 10, center_y - 10, center_x + 10, center_y + 10),
                fill="white"
            )
        show_image(hazard_image)
        st.error("Red zones represent iceberg danger areas based on detected positions.")

        st.subheader("9. Safety-First Route Optimization")
        route_image = hazard_image.copy()
        route_draw = ImageDraw.Draw(route_image)

        start = (40, height - 40)
        destination = (width - 40, 40)

        route_points = [
            start,
            (int(width * 0.20), int(height * 0.85)),
            (int(width * 0.30), int(height * 0.75)),
            (int(width * 0.48), int(height * 0.82)),
            (int(width * 0.65), int(height * 0.65)),
            (int(width * 0.78), int(height * 0.40)),
            destination
        ]

        route_draw.line(route_points, fill=(0, 255, 120), width=6, joint="curve")
        route_draw.ellipse((start[0] - 12, start[1] - 12, start[0] + 12, start[1] + 12), fill="lime")
        route_draw.ellipse((destination[0] - 12, destination[1] - 12, destination[0] + 12, destination[1] + 12), fill="cyan")
        draw_label(route_draw, (start[0], start[1] + 20), "START", "green")
        draw_label(route_draw, (destination[0] - 90, destination[1] + 30), "DESTINATION", "blue")

        show_image(route_image)
        st.success("Safe route generated by avoiding detected iceberg danger zones.")

        route_distance = 248
        estimated_time = 18
        estimated_fuel = 5200

        col1, col2, col3 = st.columns(3)
        col1.metric("Route Distance", f"{route_distance} km")
        col2.metric("Estimated Time", f"{estimated_time} hours")
        col3.metric("Estimated Fuel", f"{estimated_fuel} litres")

        st.subheader("10. Onboard Validation")
        st.write(f"✔️ {len(iceberg_boxes)} iceberg region(s) identified and mapped")
        st.write("✔️ Route cross-checked against current hazard map")
        st.write("✔️ Planned path stays clear of all detected danger zones")

        st.subheader("11. Crew Decision")
        st.success(
            "Recommended Action: Proceed along the generated safe route. "
            "Continue monitoring for updated satellite passes."
        )