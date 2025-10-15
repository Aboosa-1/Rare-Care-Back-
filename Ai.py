# ===============================================================
# Unified Flask API for Chatbot + Face Disease + X-ray Diagnosis
# ===============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import nltk, random, json, pickle, os, io
from nltk.stem.lancaster import LancasterStemmer
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import MobileNetV2, ResNet50, resnet50
from tensorflow.keras.models import load_model
from PIL import Image


app = Flask(__name__)
CORS(app)


stemmer = LancasterStemmer()
nltk.download('punkt', quiet=True)

with open("train5.json", encoding="utf-8") as file:
    data = json.load(file)

try:
    with open("data.pickle", "rb") as f:
        words, labels, training, output = pickle.load(f)
except FileNotFoundError:
    words, labels, docs_x, docs_y = [], [], [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            wrds = nltk.word_tokenize(pattern)
            words.extend(wrds)
            docs_x.append(wrds)
            docs_y.append(intent["tag"])
        if intent["tag"] not in labels:
            labels.append(intent["tag"])
    words = [stemmer.stem(w.lower()) for w in words if w != "?"]
    words = sorted(list(set(words)))
    labels = sorted(labels)
    training, output = [], []
    out_empty = [0 for _ in range(len(labels))]
    for x, doc in enumerate(docs_x):
        bag = []
        wrds = [stemmer.stem(w) for w in doc]
        for w in words:
            bag.append(1 if w in wrds else 0)
        output_row = out_empty[:]
        output_row[labels.index(docs_y[x])] = 1
        training.append(bag)
        output.append(output_row)
    training = np.array(training)
    output = np.array(output)
    with open("data.pickle", "wb") as f:
        pickle.dump((words, labels, training, output), f)

chat_model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, input_shape=(len(training[0]),), activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(len(output[0]), activation='softmax')
])
chat_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

weights_file = "abosa.weights.h5"
if os.path.isfile(weights_file):
    chat_model.load_weights(weights_file)
else:
    chat_model.fit(training, output, epochs=1000, batch_size=8)
    chat_model.save_weights(weights_file)

def bag_of_words(s, words):
    bag = [0 for _ in range(len(words))]
    s_words = nltk.word_tokenize(s.lower())
    s_words = [stemmer.stem(word) for word in s_words]
    for se in s_words:
        if se in words:
            bag[words.index(se)] = 1
    return np.array(bag)

def chat_reply(inp):
    bag = bag_of_words(inp, words)
    results = chat_model.predict(np.array([bag]))[0]
    results_index = np.argmax(results)
    tag = labels[results_index]
    if results[results_index] > 0.7:
        for tg in data["intents"]:
            if tg['tag'] == tag:
                return random.choice(tg['responses'])
    else:
        return "عذرًا، لم أفهم ذلك!"

@app.route('/chat', methods=['POST'])
def chatbot_api():
    data_req = request.get_json()
    msg = data_req.get("message", "")
    reply = chat_reply(msg)
    return jsonify({"response": reply})


face_model_path = "disease_classifier_best.keras"
model = tf.keras.models.load_model(face_model_path)
IMG_SIZE = (224, 224)

class_names = ["Acne", "Actinic Keratosis", "Basal cell carcinoma", "Eczemaa", "Healthy", "Rosacea"]

disease_info = {
    "Acne": {
        "diagnosis": "Acne detected, a common skin condition caused by clogged pores.",
        "treatment": "Use topical treatments (benzoyl peroxide, salicylic acid). Consult dermatologist if severe.",
        "doctor": "Dermatologist"
    },
    "Actinic keratosis": {
        "diagnosis": "Actinic Keratosis detected, a precancerous area of thick, scaly, or crusty skin.",
        "treatment": "Cryotherapy, topical medications, or minor surgery. Follow up with dermatologist.",
        "doctor": "Dermatologist"
    },
    "Basal cell carcinoma": {
        "diagnosis": "Basal Cell Carcinoma detected, a common type of skin cancer.",
        "treatment": "Surgical removal, cryotherapy, or topical treatments. Early treatment is essential.",
        "doctor": "Dermatologist / Oncologist"
    },
    "Eczemaa": {
        "diagnosis": "Eczema detected, a chronic condition causing skin inflammation.",
        "treatment": "Moisturizers, topical corticosteroids. Avoid triggers.",
        "doctor": "Dermatologist"
    },
    "Healthy": {
        "diagnosis": "The patient is healthy and does not have any skin diseases.",
        "treatment": "",
        "doctor": ""
    },
    "Rosacea": {
        "diagnosis": "Rosacea detected, a chronic skin condition causing redness and visible blood vessels.",
        "treatment": "Topical treatments, oral antibiotics, laser therapy. Avoid triggers.",
        "doctor": "Dermatologist"
    }
}


def predict_disease(image_path, threshold=0.5):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = resnet50.preprocess_input(img_array)
    predictions = model.predict(img_array)
    confidence = np.max(predictions)
    class_index = np.argmax(predictions)
    if confidence < threshold:
        return "Unrecognized", "Error: Unrecognized image", "N/A", "N/A"
    disease = class_names[class_index].capitalize()
    info = disease_info.get(disease, {"diagnosis": "Unknown", "treatment": "Unknown", "doctor": "Unknown"})
    return disease, info["diagnosis"], info["treatment"], info["doctor"]

@app.route('/predict_face', methods=['POST'])
def predict_face():
    if 'file' not in request.files:
        return jsonify({"error": "No image file uploaded"}), 400

    file = request.files['file']
    image_path = "temp_face.jpg"
    file.save(image_path)

    disease, diagnosis, treatment, doctor = predict_disease(image_path)
    os.remove(image_path)

    return jsonify({
        "disease": disease,
        "diagnosis": diagnosis,
        "treatment": treatment,
        "doctor": doctor
    })


xray_model_path = "medical_diagnosis_model.h5"
xray_model = load_model(xray_model_path)
xray_classes = ['covid', 'Lung_Opacity', 'Normal', 'Viral_Pneumonia']

xray_recommendations = {
    "covid": {
        "diagnosis": "COVID-19 detected.",
        "treatment": "Antiviral medications, Oxygen therapy.",
        "doctor": "Dr. Ahmed Abdallah – Respiratory Specialist"
    },
    "Lung_Opacity": {
        "diagnosis": "Lung opacity detected.",
        "treatment": "Pain relievers and corticosteroids.",
        "doctor": "Dr. Mohamed Ali – Pulmonologist"
    },
    "Normal": {
        "diagnosis": "Normal chest X-ray.",
        "treatment": "No medication required.",
        "doctor": "None"
    },
    "Viral Pneumonia": {
        "diagnosis": "Viral pneumonia detected.",
        "treatment": "Antibiotics and rest.",
        "doctor": "Dr. Hala Mostafa – Respiratory Specialist"
    }
}
    
@app.route('/predict_xray', methods=['POST'])
def predict_xray():
    if 'file' not in request.files:
        return jsonify({"error": "No X-ray image uploaded"}), 400

    file = request.files['file']
    img = load_img(io.BytesIO(file.read()), target_size=(160, 160))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = xray_model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_index = min(predicted_index, len(xray_classes) - 1)
    confidence = np.max(prediction)
    disease = xray_classes[predicted_index]

    info = xray_recommendations[disease]
    return jsonify({
        "disease": disease,
        "diagnosis": info["diagnosis"],
        "treatment": info["treatment"],
        "doctor": info["doctor"],
        "confidence": round(float(confidence * 100), 2)
    })
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
