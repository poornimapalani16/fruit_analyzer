from flask import Flask, request, jsonify, render_template_string
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

app = Flask(__name__)

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "fruit_freshness_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

# ---------------------------------------------------------
# Load model and class names
# ---------------------------------------------------------
print("Loading FruitVision AI model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    loaded_classes = json.load(f)

# Supports either ["freshapples", ...] or {"0": "freshapples", ...}
if isinstance(loaded_classes, list):
    class_names = loaded_classes
elif isinstance(loaded_classes, dict):
    try:
        class_names = [loaded_classes[str(i)] for i in range(len(loaded_classes))]
    except Exception:
        class_names = list(loaded_classes.values())
else:
    raise ValueError("Unsupported class_names.json format")

print("Classes:", class_names)

# ---------------------------------------------------------
# Fruit recommendations
# NOTE: These are project-level visual recommendations,
# not a food-safety guarantee.
# ---------------------------------------------------------
FRUIT_INFO = {
    "freshapples": {
        "fruit": "Apple",
        "emoji": "🍎",
        "status": "Fresh",
        "advice": "Looks fresh. For best quality, consider eating it within about few days.",
        "level": "good"
    },
    "freshbanana": {
        "fruit": "Banana",
        "emoji": "🍌",
        "status": "Fresh",
        "advice": "Looks fresh. Enjoy it soon; eating it within about few days is a good quality target.",
        "level": "good"
    },
    "freshoranges": {
        "fruit": "Orange",
        "emoji": "🍊",
        "status": "Fresh",
        "advice": "Looks fresh. For best quality, consider consuming it within about few days.",
        "level": "good"
    },
    "rottenapples": {
        "fruit": "Apple",
        "emoji": "🍎",
        "status": "Rotten",
        "advice": "The image shows visible signs associated with spoilage. Do not use this prediction as a guarantee of food safety.",
        "level": "danger"
    },
    "rottenbanana": {
        "fruit": "Banana",
        "emoji": "🍌",
        "status": "Rotten",
        "advice": "The image shows strong visual signs associated with spoilage. Consider discarding it rather than consuming it.",
        "level": "danger"
    },
    "rottenoranges": {
        "fruit": "Orange",
        "emoji": "🍊",
        "status": "Rotten",
        "advice": "The image shows strong visual signs associated with spoilage. Consider discarding it rather than consuming it.",
        "level": "danger"
    }
}

# ---------------------------------------------------------
# HTML + CSS in one file
# ---------------------------------------------------------
PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FruitVision AI</title>

<style>
* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    font-family: Inter, Arial, sans-serif;
    min-height: 100vh;
    background:
        radial-gradient(circle at 10% 10%, rgba(56,189,248,.12), transparent 28%),
        radial-gradient(circle at 90% 20%, rgba(34,197,94,.10), transparent 25%),
        #f7fafc;
    color: #172033;
}

.navbar {
    height: 72px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 7%;
    background: rgba(255,255,255,.88);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid #e8edf3;
    position: sticky;
    top: 0;
    z-index: 10;
}

.logo {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 21px;
    font-weight: 800;
}

.logo-icon {
    width: 40px;
    height: 40px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: #e9f8ef;
    font-size: 23px;
}

.badge {
    padding: 8px 13px;
    border-radius: 30px;
    background: #eef8ff;
    color: #0878b9;
    font-size: 13px;
    font-weight: 700;
}

.hero {
    text-align: center;
    padding: 58px 20px 30px;
}

.hero h1 {
    font-size: clamp(34px, 5vw, 56px);
    line-height: 1.05;
    letter-spacing: -2px;
    margin-bottom: 15px;
}

.hero h1 span {
    color: #10a66a;
}

.hero p {
    max-width: 680px;
    margin: auto;
    color: #667085;
    font-size: 17px;
    line-height: 1.7;
}

.container {
    width: min(1050px, 92%);
    margin: 20px auto 70px;
}

.card {
    background: rgba(255,255,255,.94);
    border: 1px solid #e5eaf0;
    border-radius: 24px;
    box-shadow: 0 18px 50px rgba(24,39,75,.08);
    padding: 28px;
}

.upload-zone {
    border: 2px dashed #b9d9e9;
    border-radius: 20px;
    min-height: 300px;
    display: grid;
    place-items: center;
    text-align: center;
    padding: 35px;
    cursor: pointer;
    transition: .25s;
    background: #fbfdff;
}

.upload-zone:hover,
.upload-zone.drag {
    border-color: #16a778;
    background: #f3fcf8;
    transform: translateY(-2px);
}

.upload-icon {
    font-size: 52px;
    margin-bottom: 12px;
}

.upload-zone h2 {
    font-size: 21px;
    margin-bottom: 8px;
}

.upload-zone p {
    color: #7a8597;
    margin-bottom: 18px;
}

.choose-btn,
.analyze-btn {
    border: none;
    border-radius: 12px;
    padding: 13px 22px;
    font-size: 15px;
    font-weight: 800;
    cursor: pointer;
}

.choose-btn {
    background: #172033;
    color: white;
}

.analyze-btn {
    width: 100%;
    margin-top: 18px;
    background: #10a66a;
    color: white;
    font-size: 16px;
    padding: 15px;
}

.analyze-btn:hover {
    background: #078b58;
}

input[type=file] {
    display: none;
}

.preview {
    display: none;
    text-align: center;
}

.preview img {
    max-width: 100%;
    max-height: 360px;
    border-radius: 18px;
    object-fit: contain;
}

.file-name {
    margin-top: 12px;
    color: #667085;
    font-size: 14px;
}

.loading {
    display: none;
    text-align: center;
    padding: 25px;
}

.spinner {
    width: 40px;
    height: 40px;
    margin: auto auto 12px;
    border: 4px solid #dcefe7;
    border-top-color: #10a66a;
    border-radius: 50%;
    animation: spin .8s linear infinite;
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

.result {
    display: none;
    margin-top: 24px;
}

.result-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
}

.result-title {
    font-size: 30px;
    font-weight: 850;
}

.status {
    display: inline-block;
    margin-top: 7px;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 13px;
    font-weight: 800;
}

.status.good {
    color: #087443;
    background: #e6f8ef;
}

.status.danger {
    color: #b42318;
    background: #fff0ee;
}

.confidence {
    text-align: right;
}

.confidence strong {
    display: block;
    font-size: 30px;
}

.confidence span {
    color: #7a8597;
    font-size: 13px;
}

.result-grid {
    display: grid;
    grid-template-columns: 1fr 1.25fr;
    gap: 20px;
    margin-top: 24px;
}

.info-box {
    padding: 20px;
    border-radius: 18px;
    background: #f7fafc;
    border: 1px solid #edf1f5;
}

.info-box h3 {
    font-size: 14px;
    color: #667085;
    margin-bottom: 9px;
}

.info-box p {
    line-height: 1.6;
}

.recommendation {
    padding: 22px;
    border-radius: 18px;
    background: linear-gradient(135deg, #eefaf5, #f7fcff);
    border: 1px solid #dcefe7;
}

.recommendation h3 {
    margin-bottom: 8px;
}

.note {
    margin-top: 20px;
    padding: 13px 16px;
    border-radius: 12px;
    background: #fff8e7;
    color: #7a5b00;
    font-size: 12px;
    line-height: 1.5;
}

.footer {
    text-align: center;
    color: #8a94a6;
    padding: 25px;
    font-size: 13px;
}

@media (max-width: 720px) {
    .navbar {
        padding: 0 5%;
    }

    .badge {
        display: none;
    }

    .hero {
        padding-top: 38px;
    }

    .card {
        padding: 18px;
    }

    .result-grid {
        grid-template-columns: 1fr;
    }

    .confidence {
        text-align: left;
    }
}
</style>
</head>

<body>

<nav class="navbar">
    <div class="logo">
        <div class="logo-icon">🍎</div>
        <div>FruitVision <span style="color:#10a66a;">AI</span></div>
    </div>
    
</nav>

<section class="hero">
    <h1>Know Your Fruit's <span>Freshness</span></h1>
    <p>
        Upload a fruit image and let our CNN model identify the fruit type
        and estimate whether it appears fresh or spoiled.
    </p>
</section>

<main class="container">

<div class="card">

    <label class="upload-zone" id="uploadZone" for="imageInput">
        <div id="uploadContent">
            <div class="upload-icon">📸</div>
            <h2>Upload a fruit image</h2>
            <p>JPG, JPEG or PNG • Clear images work best</p>
            <span class="choose-btn">Choose Image</span>
        </div>

        <div class="preview" id="preview">
            <img id="previewImage" alt="Fruit preview">
            <div class="file-name" id="fileName"></div>
        </div>
    </label>

    <input type="file" id="imageInput" accept="image/png,image/jpeg,image/jpg">

    <button class="analyze-btn" id="analyzeBtn" disabled>
        🔍 Analyze Freshness
    </button>

    <div class="loading" id="loading">
        <div class="spinner"></div>
        <strong>Analyzing your fruit...</strong>
        <p style="color:#7a8597;margin-top:6px;">CNN model is processing the image</p>
    </div>

    <section class="result" id="result">

        <div class="result-header">
            <div>
                <div class="result-title" id="fruitTitle">Apple 🍎</div>
                <span class="status" id="status">Fresh</span>
            </div>

            <div class="confidence">
                <strong id="confidence">--%</strong>
                <span>Model confidence</span>
            </div>
        </div>

        <div class="result-grid">

            <div class="info-box">
                <h3>DETECTED FRUIT</h3>
                <p id="detectedFruit">Apple</p>
            </div>

            <div class="recommendation">
                <h3>💡 Recommendation</h3>
                <p id="advice"></p>
            </div>

        </div>

        <div class="note">
            ⚠️ This application provides a visual ML estimate for educational
            and project purposes. It cannot determine food safety, toxins,
            or exact remaining shelf life.
        </div>

    </section>

</div>

</main>

<div class="footer">
    FruitVision AI • CNN-based Fruit Freshness Analyzer
</div>

<script>
const input = document.getElementById("imageInput");
const zone = document.getElementById("uploadZone");
const uploadContent = document.getElementById("uploadContent");
const preview = document.getElementById("preview");
const previewImage = document.getElementById("previewImage");
const fileName = document.getElementById("fileName");
const analyzeBtn = document.getElementById("analyzeBtn");
const loading = document.getElementById("loading");
const result = document.getElementById("result");

let selectedFile = null;

input.addEventListener("change", function() {
    if (!this.files.length) return;

    selectedFile = this.files[0];

    previewImage.src = URL.createObjectURL(selectedFile);
    fileName.textContent = selectedFile.name;

    uploadContent.style.display = "none";
    preview.style.display = "block";
    analyzeBtn.disabled = false;
    result.style.display = "none";
});

["dragenter", "dragover"].forEach(eventName => {
    zone.addEventListener(eventName, e => {
        e.preventDefault();
        zone.classList.add("drag");
    });
});

["dragleave", "drop"].forEach(eventName => {
    zone.addEventListener(eventName, e => {
        e.preventDefault();
        zone.classList.remove("drag");
    });
});

zone.addEventListener("drop", e => {
    if (e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        input.dispatchEvent(new Event("change"));
    }
});

analyzeBtn.addEventListener("click", async function() {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append("image", selectedFile);

    analyzeBtn.style.display = "none";
    loading.style.display = "block";
    result.style.display = "none";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        document.getElementById("fruitTitle").textContent =
            data.fruit + " " + data.emoji;

        const status = document.getElementById("status");
        status.textContent = data.status;
        status.className = "status " + data.level;

        document.getElementById("confidence").textContent =
            data.confidence.toFixed(1) + "%";

        document.getElementById("detectedFruit").textContent =
            data.fruit;

        document.getElementById("advice").textContent =
            data.advice;

        result.style.display = "block";

    } catch (error) {
        alert(error.message);
    } finally {
        loading.style.display = "none";
        analyzeBtn.style.display = "block";
    }
});
</script>

</body>
</html>
"""

# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(PAGE)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Please upload an image."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Please select an image."}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((224, 224))

        arr = np.array(image, dtype=np.float32)

        # The model already contains a Rescaling layer.
        arr = np.expand_dims(arr, axis=0)

        predictions = model.predict(arr, verbose=0)[0]

        # Model has 6 output classes.
        # If outputs are logits, convert them to probabilities.
        if np.min(predictions) < 0 or not np.isclose(np.sum(predictions), 1.0, atol=1e-3):
            predictions = tf.nn.softmax(predictions).numpy()

        index = int(np.argmax(predictions))
        confidence = float(predictions[index] * 100)

        predicted_class = class_names[index]

        info = FRUIT_INFO.get(predicted_class, {
            "fruit": predicted_class,
            "emoji": "🍓",
            "status": "Unknown",
            "advice": "The model detected this class, but no recommendation is available.",
            "level": "good"
        })

        return jsonify({
            "class": predicted_class,
            "fruit": info["fruit"],
            "emoji": info["emoji"],
            "status": info["status"],
            "confidence": confidence,
            "advice": info["advice"],
            "level": info["level"]
        })

    except Exception as e:
        print("Prediction error:", repr(e))
        return jsonify({"error": "Could not analyze this image. Please try another clear fruit image."}), 500


if __name__ == "__main__":
    print("\n🍎 FruitVision AI is starting...")
    print("Open: http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)