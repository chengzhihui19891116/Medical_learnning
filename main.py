"""一键训练 + 预测示例：python main.py"""
from decision_make.aspiration_model import train, predict

CSV_PATH = "decision_make/sample_data.csv"
MODEL_PATH = "decision_make/aspiration_model.joblib"


if __name__ == "__main__":
    # 1) 训练模型（已训练过可注释掉这一行）
    train(CSV_PATH, MODEL_PATH)

    # 2) 对一个新病人做反吸风险预测
    demo_patient = {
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
    result = predict(MODEL_PATH, demo_patient)
    print("\n===== 新病人反吸风险预测 =====")
    print(f"风险等级: {result['risk_level']}")
    print(f"高风险概率: {result['probability']:.2%}")
    print(f"标签 (0=低,1=高): {result['risk_label']}")

