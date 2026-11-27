from flask import Flask, render_template, request, redirect, url_for
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from database import save_prediction


app = Flask(__name__)


# Load trained model
model = load_model("models/model.h5")


UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Class labels
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']



# Medical explanation function
def get_tumor_info(prediction):

    info = {

        "glioma": {
            "description": "Glioma is a type of brain tumor that develops from glial cells in the brain.",
            "next_steps": "Consult a neurologist or neurosurgeon. Further MRI review and medical diagnosis are recommended."
        },

        "meningioma": {
            "description": "Meningioma is a tumor that arises from the membranes covering the brain and spinal cord.",
            "next_steps": "Doctor consultation is recommended to evaluate size, symptoms, and treatment options."
        },

        "pituitary": {
            "description": "Pituitary tumor affects the pituitary gland and may influence hormones, vision, or headaches.",
            "next_steps": "Consult an endocrinologist or neurosurgeon. Hormonal tests and specialist review may be needed."
        },

        "notumor": {
            "description": "No tumor-like pattern was strongly detected by the AI model in this MRI image.",
            "next_steps": "If symptoms still exist, medical consultation is still recommended for proper confirmation."
        }

    }


    return info.get(prediction, {
        "description": "No description available.",
        "next_steps": "Please consult a doctor for further evaluation."
    })




@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        # Get patient details
        name = request.form.get("name")
        age = request.form.get("age")
        gender = request.form.get("gender")


        file = request.files.get("file")


        if file and file.filename:


            filepath = os.path.join(
                UPLOAD_FOLDER,
                file.filename
            )

            file.save(filepath)



            # Image preprocessing
            img = image.load_img(
                filepath,
                target_size=(150,150)
            )


            img_array = image.img_to_array(img)

            img_array = img_array / 255.0

            img_array = np.expand_dims(
                img_array,
                axis=0
            )



            # Prediction
            prediction_array = model.predict(img_array)[0]


            predicted_index = np.argmax(prediction_array)


            prediction = class_names[predicted_index]


            accuracy = round(
                float(prediction_array[predicted_index] * 100),
                2
            )


            image_file = file.filename



            # Get medical explanation
            tumor_info = get_tumor_info(prediction)


            description = tumor_info["description"]

            next_steps = tumor_info["next_steps"]




            # Save prediction report in MongoDB

            report = {

                "name": name,

                "age": age,

                "gender": gender,

                "image_file": image_file,

                "prediction": prediction,

                "confidence": accuracy,

                "actual_result": ""

            }


            save_prediction(report)



            # Send result to result page

            return redirect(url_for(
                "index",
                prediction=prediction,
                accuracy=accuracy,
                image_file=image_file,
                description=description,
                next_steps=next_steps,
                name=name,
                age=age,
                gender=gender
            ))



    # Default values when opening website

    prediction = request.args.get("prediction")

    accuracy = request.args.get("accuracy")

    image_file = request.args.get("image_file")

    description = request.args.get("description")

    next_steps = request.args.get("next_steps")

    name = request.args.get("name")

    age = request.args.get("age")

    gender = request.args.get("gender")



    return render_template(
        "index.html",
        prediction=prediction,
        accuracy=accuracy,
        image_file=image_file,
        description=description,
        next_steps=next_steps,
        name=name,
        age=age,
        gender=gender
    )




@app.route("/how-it-works")
def how_it_works():

    return render_template("how_it_works.html")



if __name__ == "__main__":

    app.run(debug=True)