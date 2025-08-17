from flask import Flask, render_template, request
import joblib

# Load trained model
model = joblib.load("news_classifier_model.pkl")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    text_input = ""
    if request.method == "POST":
        text_input = request.form["news_text"]
        prediction = model.predict([text_input])[0]
    return render_template("index.html", prediction=prediction, text_input=text_input,name ="Apu")

if __name__ == "__main__":
    app.run(debug=True)
