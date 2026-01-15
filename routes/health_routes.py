from flask import Blueprint, render_template, request, jsonify
from model.predictor import predict_health_risk

health_bp = Blueprint("health", __name__)

@health_bp.route("/")
def home():
    return render_template("index.html")

@health_bp.route("/predict", methods=["POST"])
def predict():
    data = request.form.to_dict()
    result = predict_health_risk(data)
    return render_template("result.html", prediction=result)

# API endpoint
@health_bp.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    result = predict_health_risk(data)
    return jsonify({"health_risk": result})
