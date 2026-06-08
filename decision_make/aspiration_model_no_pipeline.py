"""
不用 Pipeline 的版本 —— 每一步手动拆开写
这样你能看清楚数据是怎么一步步处理的
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 特征定义
# ============================================================
NUMERIC_FEATURES = ["age", "swallow_score", "gcs", "albumin", "bmi"]
CATEGORICAL_FEATURES = ["gender", "gerd_history", "stroke_history",
                        "tube_feeding", "mech_ventilation", "sedation",
                        "body_position"]
TARGET = "aspiration_risk"


def train_no_pipeline(csv_path: str, model_out: str = "aspiration_model_no_pipe.joblib"):
    # ========================================
    # 第 1 步：读数据
    # ========================================
    df = pd.read_csv(csv_path)
    print(f"读入数据: {len(df)} 条记录")
    print(f"其中高风险: {df[TARGET].sum()} 条, 低风险: {(df[TARGET]==0).sum()} 条\n")

    # ========================================
    # 第 2 步：分出特征和标签
    # ========================================
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].astype(int)

    # ========================================
    # 第 3 步：划分训练集和测试集
    # （先划分，再处理数据，防止数据泄漏）
    # ========================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条\n")

    # ========================================
    # 第 4 步：处理缺失值（手动填充）
    # ========================================
    # 数值列：用训练集的中位数填充
    numeric_medians = X_train[NUMERIC_FEATURES].median()
    print("数值列的中位数（用来填充空值）:")
    for col, val in numeric_medians.items():
        print(f"  {col}: {val}")

    X_train[NUMERIC_FEATURES] = X_train[NUMERIC_FEATURES].fillna(numeric_medians)
    X_test[NUMERIC_FEATURES] = X_test[NUMERIC_FEATURES].fillna(numeric_medians)  # 用训练集的中位数！

    # 类别列：用训练集的众数填充
    categorical_modes = {}
    print("\n类别列的众数（用来填充空值）:")
    for col in CATEGORICAL_FEATURES:
        mode_val = X_train[col].mode()[0]
        categorical_modes[col] = mode_val
        print(f"  {col}: {mode_val}")
        X_train[col] = X_train[col].fillna(mode_val)
        X_test[col] = X_test[col].fillna(mode_val)

    # ========================================
    # 第 5 步：数值特征标准化
    # ========================================
    scaler = StandardScaler()
    # fit 只用训练集（学习均值和方差）
    scaler.fit(X_train[NUMERIC_FEATURES])

    print("\n标准化参数（从训练集学到的）:")
    for i, col in enumerate(NUMERIC_FEATURES):
        print(f"  {col}: 均值={scaler.mean_[i]:.2f}, 标准差={scaler.scale_[i]:.2f}")

    # transform 训练集和测试集
    X_train_numeric = scaler.transform(X_train[NUMERIC_FEATURES])
    X_test_numeric = scaler.transform(X_test[NUMERIC_FEATURES])

    print("\n标准化前后对比（第一条训练数据）:")
    for i, col in enumerate(NUMERIC_FEATURES):
        print(f"  {col}: {X_train[NUMERIC_FEATURES].iloc[0, i]} → {X_train_numeric[0, i]:.4f}")

    # ========================================
    # 第 6 步：类别特征独热编码
    # ========================================
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # fit 只用训练集
    encoder.fit(X_train[CATEGORICAL_FEATURES])

    X_train_categorical = encoder.transform(X_train[CATEGORICAL_FEATURES])
    X_test_categorical = encoder.transform(X_test[CATEGORICAL_FEATURES])

    cat_column_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    print(f"\n独热编码后的列名 ({len(cat_column_names)} 个):")
    for name in cat_column_names:
        print(f"  {name}")

    print("\n编码前后对比（第一条训练数据）:")
    for i, col in enumerate(CATEGORICAL_FEATURES):
        print(f"  {col}: \"{X_train[CATEGORICAL_FEATURES].iloc[0, i]}\"", end="")
    print()
    print(f"  编码后: {X_train_categorical[0]}")

    # ========================================
    # 第 7 步：把数值和类别拼在一起
    # ========================================
    X_train_final = np.hstack([X_train_numeric, X_train_categorical])
    X_test_final = np.hstack([X_test_numeric, X_test_categorical])

    all_column_names = NUMERIC_FEATURES + cat_column_names
    print(f"\n最终特征矩阵: {X_train_final.shape[1]} 列")
    print(f"  = {len(NUMERIC_FEATURES)} 个数值特征 + {len(cat_column_names)} 个编码后的类别特征")

    # ========================================
    # 第 8 步：训练随机森林（这才是真正的算法）
    # ========================================
    print("\n===== 开始训练随机森林 =====")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_final, y_train)
    print(f"训练完成! 共 {model.n_estimators} 棵树")

    # ========================================
    # 第 9 步：评估
    # ========================================
    y_pred = model.predict(X_test_final)
    y_proba = model.predict_proba(X_test_final)[:, 1]

    print("\n===== 模型评估 =====")
    print(classification_report(y_test, y_pred, target_names=["低风险", "高风险"]))
    try:
        print(f"AUC: {roc_auc_score(y_test, y_proba):.4f}")
    except ValueError:
        pass
    print("混淆矩阵:")
    print(confusion_matrix(y_test, y_pred))

    # 特征重要性
    print("\n===== 特征重要性 (Top 10) =====")
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:10]
    for i in order:
        print(f"  {all_column_names[i]:30s}  {importances[i]:.4f}")

    # ========================================
    # 第 10 步：保存所有需要的东西
    # （没有 Pipeline，需要分别保存每个组件）
    # ========================================
    save_data = {
        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
    }
    joblib.dump(save_data, model_out)
    print(f"\n✅ 模型已保存到: {os.path.abspath(model_out)}")
    return save_data


def predict_no_pipeline(model_path: str, patient: dict) -> dict:
    """
    不用 Pipeline 的预测 —— 手动重复训练时的每一步处理
    """
    # 加载保存的所有组件
    save_data = joblib.load(model_path)
    model = save_data["model"]
    scaler = save_data["scaler"]
    encoder = save_data["encoder"]
    numeric_medians = save_data["numeric_medians"]
    categorical_modes = save_data["categorical_modes"]

    df = pd.DataFrame([patient])

    # 手动填充缺失值
    for col in NUMERIC_FEATURES:
        if col not in df.columns or pd.isna(df[col].iloc[0]):
            df[col] = numeric_medians[col]
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns or pd.isna(df[col].iloc[0]):
            df[col] = categorical_modes[col]

    # 手动标准化
    numeric_data = scaler.transform(df[NUMERIC_FEATURES])

    # 手动独热编码
    categorical_data = encoder.transform(df[CATEGORICAL_FEATURES])

    # 手动拼接
    final_data = np.hstack([numeric_data, categorical_data])

    # 预测
    proba = float(model.predict_proba(final_data)[0, 1])
    label = int(proba >= 0.5)

    if proba >= 0.75:
        level = "🔴 高风险"
    elif proba >= 0.4:
        level = "🟡 中风险"
    else:
        level = "🟢 低风险"

    return {"risk_label": label, "probability": proba, "risk_level": level}


# ============================================================
# 直接运行
# ============================================================
if __name__ == "__main__":
    CSV_PATH = "decision_make/sample_data.csv"
    MODEL_PATH = "decision_make/aspiration_model_no_pipe.joblib"

    # 训练
    train_no_pipeline(CSV_PATH, MODEL_PATH)

    # 预测
    demo_patient = {
        "age": 80, "swallow_score": 5, "gcs": 9, "albumin": 26, "bmi": 18.2,
        "gender": "male", "gerd_history": "yes", "stroke_history": "yes",
        "tube_feeding": "yes", "mech_ventilation": "no", "sedation": "yes",
        "body_position": "supine",
    }
    result = predict_no_pipeline(MODEL_PATH, demo_patient)
    print("\n===== 新病人反吸风险预测 =====")
    print(f"风险等级: {result['risk_level']}")
    print(f"高风险概率: {result['probability']:.2%}")

