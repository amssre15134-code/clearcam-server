#!/usr/bin/env python3
"""
ClearCam Enhancement Server — Cloud Deployment
Works 24/7 on Railway.app for free!
"""

from flask import Flask, request, Response, jsonify
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import json
import os
import traceback
import google.generativeai as genai

app = Flask(__name__)

# API key from environment variable (set in Railway dashboard)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
PORT = int(os.environ.get("PORT", 5000))


def get_gemini_params(pil_image):
    try:
        if not GEMINI_API_KEY:
            raise ValueError("No API key set")
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-2.0-flash")
        prompt = """Analyze this photo. Return ONLY raw JSON (no markdown):
{
  "brightness": <0.7-1.4>,
  "contrast": <0.8-1.5>,
  "sharpness": <1.0-3.0>,
  "color": <0.8-1.4>,
  "denoise_strength": <5-15>,
  "clahe_clip": <1.0-4.0>,
  "notes": "<issues found>"
}"""
        response = model.generate_content([pil_image, prompt])
        text = response.text.strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        params = json.loads(text.strip())
        print(f"✅ Gemini: {params.get('notes', '')}")
        return params
    except Exception as e:
        print(f"⚠️ Gemini failed: {e} — using defaults")
        return {
            "brightness": 1.05, "contrast": 1.15,
            "sharpness": 1.6,   "color": 1.1,
            "denoise_strength": 10, "clahe_clip": 2.0
        }


def enhance_image(img_bytes):
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    print(f"📸 Image: {pil_img.width}x{pil_img.height}")

    # Gemini analysis
    thumb = pil_img.copy()
    thumb.thumbnail((1024, 1024))
    params = get_gemini_params(thumb)

    # OpenCV enhancement
    img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Denoise
    s = int(params.get("denoise_strength", 10))
    img_cv = cv2.fastNlMeansDenoisingColored(img_cv, None, s, s, 7, 21)

    # CLAHE
    clip = float(params.get("clahe_clip", 2.0))
    lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    img_cv = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)

    # Sharpen
    blur = cv2.GaussianBlur(img_cv, (0, 0), 3)
    img_cv = cv2.addWeighted(img_cv, 1.5, blur, -0.5, 0)

    # PIL adjustments from Gemini params
    result = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    result = ImageEnhance.Brightness(result).enhance(float(params.get("brightness", 1.0)))
    result = ImageEnhance.Contrast(result).enhance(float(params.get("contrast", 1.0)))
    result = ImageEnhance.Sharpness(result).enhance(float(params.get("sharpness", 1.5)))
    result = ImageEnhance.Color(result).enhance(float(params.get("color", 1.0)))

    out = io.BytesIO()
    result.save(out, format="JPEG", quality=97)
    print(f"✅ Done! {out.tell()//1024}KB")
    out.seek(0)
    return out.getvalue()


@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "ok", "message": "ClearCam Server is running! 📸"})


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok", "message": "ClearCam Server is running! 📸"})


@app.route("/enhance", methods=["POST"])
def enhance():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image"}), 400
        img_bytes = request.files["image"].read()
        enhanced = enhance_image(img_bytes)
        resp = Response(enhanced, status=200, mimetype="image/jpeg")
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Content-Length"] = str(len(enhanced))
        return resp
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"ClearCam Server starting on port {PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
