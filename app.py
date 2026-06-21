import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import pandas as pd
import time

# ====================================
# CẤU HÌNH
# ====================================

IMG_SIZE = (200, 200)

st.set_page_config(
    page_title="Khám phá Đường chỉ tay",
    page_icon="🔮",
    layout="centered"
)
st.markdown("""
<style>

/* ===== Nền gradient ===== */
.stApp{
    background: linear-gradient(
        135deg,
        #4338ca,
        #06b6d4,
        #9333ea
    );
}

/* ===== Khung chính ===== */
.block-container{
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(20px);
    padding:2rem;
    border-radius:30px;
    border:1px solid rgba(255,255,255,0.3);
}

/* ===== Chữ ===== */
p, label, div{
    color:white !important;
}

h1,h2,h3,h4{
    color:white !important;
}

/* ===== Card kết quả ===== */
[data-testid="stMetric"]{
    background: rgba(255,255,255,0.2);
    backdrop-filter: blur(15px);
    border-radius:25px;
    padding:15px;
    border:1px solid rgba(255,255,255,0.2);
}

/* ===== Nút ===== */
div.stButton > button{
    background: linear-gradient(
        90deg,
        #f43f5e,
        #ec4899
    );
    color:white !important;
    border:none;
    border-radius:20px;
    height:60px;
    width:100%;
    font-size:20px;
    font-weight:bold;
}

/* ===== Progress bar ===== */
.stProgress > div > div{
    background: linear-gradient(
        90deg,
        #22c55e,
        #06b6d4
    );
}

</style>
""", unsafe_allow_html=True)
# ====================================
# LOAD MODEL
# ====================================

@st.cache_resource
def load_models():

    tamdao_model = tf.keras.models.load_model("tamdao.h5")
    tridao_model = tf.keras.models.load_model("tridao.h5")
    sinhdao_model = tf.keras.models.load_model("sinhdao.h5")

    return tamdao_model, tridao_model, sinhdao_model

tamdao_model, tridao_model, sinhdao_model = load_models()

# ====================================
# XỬ LÝ ẢNH
# ====================================

def preprocess(img):

    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)

    img = np.array(img)
    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    return img

# ====================================
# DỰ ĐOÁN
# ====================================

def predict_label(model, img):

    pred = model.predict(img, verbose=0)

    confidence = float(np.max(pred) * 100)

    label = "Dài" if np.argmax(pred) == 0 else "Ngắn"

    return label, confidence

# ====================================
# Ý NGHĨA
# ====================================

def tamdao_meaning(result):

    if result == "Dài":
        return """
❤️ Tâm đạo dài

• Giàu cảm xúc
• Coi trọng các mối quan hệ
• Dễ đồng cảm với người khác
"""
    else:
        return """
❤️ Tâm đạo ngắn

• Thiên về lý trí
• Ít để cảm xúc chi phối
• Thực tế trong tình cảm
"""

def tridao_meaning(result):

    if result == "Dài":
        return """
🧠 Trí đạo dài

• Suy nghĩ sâu sắc
• Thích phân tích
• Có xu hướng lập kế hoạch trước khi hành động
"""
    else:
        return """
🧠 Trí đạo ngắn

• Quyết đoán
• Phản ứng nhanh
• Ưa hành động
"""

def sinhdao_meaning(result):

    if result == "Dài":
        return """
🌱 Sinh đạo dài

• Sức sống tốt
• Bền bỉ
• Kiên trì trước khó khăn
"""
    else:
        return """
🌱 Sinh đạo ngắn

• Năng động
• Linh hoạt
• Thích trải nghiệm mới
"""

# ====================================
# GIAO DIỆN
# ====================================
st.markdown("""
<div style="
padding:35px;
border-radius:30px;
background:rgba(255,255,255,0.15);
backdrop-filter:blur(20px);
text-align:center;
color:white;
border:1px solid rgba(255,255,255,0.3);
">

<h1>🔮 KHÁM PHÁ ĐƯỜNG CHỈ TAY</h1>

<h3>
Ứng dụng AI phân tích Tâm đạo • Trí đạo • Sinh đạo
</h3>

</div>
""", unsafe_allow_html=True)


st.write(
    "Tải ảnh hoặc chụp ảnh lòng bàn tay để AI phân tích."
)
audio_file = open("music.mp3", "rb")
audio_bytes = audio_file.read()

import base64

audio_base64 = base64.b64encode(audio_bytes).decode()

audio_html = f"""
<audio autoplay loop>
    <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
</audio>
"""

st.markdown(audio_html, unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📁 Tải ảnh", "📸 Chụp ảnh"])

uploaded_image = None

with tab1:
    uploaded_image = st.file_uploader(
        "Chọn ảnh bàn tay",
        type=["jpg", "jpeg", "png"]
    )

with tab2:
    camera_image = st.camera_input(
        "Chụp ảnh bằng webcam"
    )

    if camera_image:
        uploaded_image = camera_image

# ====================================
# PHÂN TÍCH
# ====================================

if uploaded_image is not None:

    image = Image.open(uploaded_image)

    st.image(
        image,
        caption="Ảnh đầu vào",
        use_container_width=True
    )

    if st.button("🚀 PHÂN TÍCH NGAY"):

        img = preprocess(image)

        with st.spinner("🤖 AI đang đọc đường chỉ tay..."):

                progress_bar = st.progress(0)

                for percent in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(percent + 1)

                tamdao, tam_conf = predict_label(
                    tamdao_model,
                    img
                )

                tridao, tri_conf = predict_label(
                    tridao_model,
                    img
                )

                sinhdao, sinh_conf = predict_label(
                    sinhdao_model,
                    img
                )


        st.success("✅ Phân tích hoàn tất!")
        st.balloons()

        st.header("📋 Kết quả")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "❤️ Tâm đạo",
                tamdao,
                f"{tam_conf:.1f}%"
            )

        with col2:
            st.metric(
                "🧠 Trí đạo",
                tridao,
                f"{tri_conf:.1f}%"
            )

        with col3:
            st.metric(
                "🌱 Sinh đạo",
                sinhdao,
                f"{sinh_conf:.1f}%"
            )

        st.subheader("📊 Độ tin cậy")

        st.write("❤️ Tâm đạo")
        st.progress(int(tam_conf))

        st.write("🧠 Trí đạo")
        st.progress(int(tri_conf))

        st.write("🌱 Sinh đạo")
        st.progress(int(sinh_conf))

        df = pd.DataFrame({
            "Đường chỉ tay": [
                "Tâm đạo",
                "Trí đạo",
                "Sinh đạo"
            ],
            "Độ tin cậy": [
                tam_conf,
                tri_conf,
                sinh_conf
            ]
        })

        st.subheader("📈 Biểu đồ độ tin cậy")

        st.bar_chart(
            df,
            x="Đường chỉ tay",
            y="Độ tin cậy"
        )

        avg_conf = (
            tam_conf +
            tri_conf +
            sinh_conf
        ) / 3

        st.markdown(f"""
<div style="
background:rgba(255,255,255,0.2);
padding:30px;
border-radius:30px;
backdrop-filter:blur(20px);
text-align:center;
">

<h2 style="color:white;">
🎯 Độ tin cậy trung bình
</h2>

<h1 style="
color:#facc15;
font-size:55px;
">
{avg_conf:.1f}%
</h1>

</div>
""", unsafe_allow_html=True)
        st.header("🔮 Ý nghĩa")

        st.info(tamdao_meaning(tamdao))
        st.info(tridao_meaning(tridao))
        st.info(sinhdao_meaning(sinhdao))

        st.header("📌 Tổng kết")

        st.success(
            f"""
❤️ Tâm đạo: {tamdao}

🧠 Trí đạo: {tridao}

🌱 Sinh đạo: {sinhdao}

Kết quả chỉ mang tính tham khảo và phục vụ mục đích học tập, nghiên cứu AI.
"""
        )

st.markdown("""
<hr>

<div style="
text-align:center;
color:white;
">

<h3>🔮 Khám phá Đường Chỉ Tay</h3>

Ứng dụng AI sử dụng CNN<br>

Đồ án học phần Trí tuệ nhân tạo

<br><br>

<i>Kết quả chỉ mang tính tham khảo</i>

</div>

""", unsafe_allow_html=True)
###chạy cd /d P:\KhamPhaChiTay r chạy dir, nếu có file py thì mới chạy tiếp streamlit run app.py để hiện app
