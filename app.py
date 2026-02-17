from flask import Flask, render_template, request
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

model = load_model("model/smart_sorting_model.h5")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        file = request.files["file"]

        if file:
            os.makedirs("static", exist_ok=True)
            filepath = os.path.join("static", file.filename)
            file.save(filepath)



            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            prediction = model.predict(img_array)

            if prediction[0][0] > 0.5:
                result = "Rotten"
            else:
                result = "Fresh"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
