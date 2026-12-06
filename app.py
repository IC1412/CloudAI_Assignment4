import tensorflow as tf
from flask import Flask, jsonify, request

MODEL_PATH  = "cats_vs_dogs_slim.keras"

CLASS_NAMES = ["cat", "dog"] 

MAX_UPLOAD_BYTES = 5 * 1024 * 1024       # 5 MB
MAX_PIXELS = 25_000_000

UNSURE_BELOW = 0.60 

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
IMG_H, IMG_W = model.input_shape[1], model.input_shape[2]

def error(message, code=400):
    return jsonify(error=message), code

@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    upload = request.files.get("file")
    if upload is None:
        return error("No file was uploaded.")
    data = upload.read()
    if not data:
        return error("The uploaded file is empty.")

    try:
        img = tf.io.decode_image(data, channels=3, expand_animations=False)
    except Exception:
        return error("The file is not a valid JPEG or PNG image.")

    height, width = int(img.shape[0]), int(img.shape[1])
    if height < 32 or width < 32:
        return error("The image is too small (minimum 32x32 pixels).")
    if height * width > MAX_PIXELS:
        return error("The image is too large.")

    img = tf.image.resize(img, (IMG_H, IMG_W))
    p = float(model.predict(tf.expand_dims(img, 0), verbose=0)[0][0])  # P(CLASS_NAMES[1])

    index = int(p > 0.5)
    confidence = p if index == 1 else 1.0 - p
    return jsonify(label=CLASS_NAMES[index],
                   confidence=round(confidence, 4),
                   unsure=confidence < UNSURE_BELOW)


@app.errorhandler(413)
def too_large(_):
    return error("The image is larger than 5 MB.", 413)


@app.errorhandler(500)
def server_error(_):
    return error("Something went wrong on the server.", 500)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7567)