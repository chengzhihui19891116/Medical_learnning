"""预测入口：python -m decision_make.predict"""
from decision_make.aspiration_model import predict

if __name__ == "__main__":
    new_patient = {
        "age": 80,
        "swallow_score": 5,
        "gcs": 9,
        "albumin": 26,
        "bmi": 18.2,
        "gender": "male",
        "gerd_history": "yes",
        "stroke_history": "yes",
        "tube_feeding": "yes",
        "mech_ventilation": "no",
        "sedation": "yes",
        "body_position": "supine",
    }

    result = predict(
        model_path="decision_make/aspiration_model.joblib",
        patient=new_patient,
    )
    print("===== 反吸风险预测结果 =====")
    print(f"风险等级: {result['risk_level']}")
    print(f"高风险概率: {result['probability']:.2%}")
    print(f"标签 (0=低,1=高): {result['risk_label']}")

