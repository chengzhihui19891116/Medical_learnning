"""
反吸（误吸）风险预测模型
- 支持从 CSV 加载医院数据
- 自动处理数值/类别特征、缺失值
- 使用随机森林 + 概率输出
- 提供特征重要性解释
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 特征定义（根据临床指南 + 医院数据字段调整）
# ============================================================
NUMERIC_FEATURES = [
    "age",                 # 年龄
    "swallow_score",       # 洼田饮水试验评分 (1-5)
    "gcs",                 # 格拉斯哥昏迷评分 (3-15)
    "albumin",             # 血清白蛋白 (g/L)
    "bmi",                 # 体重指数
]

CATEGORICAL_FEATURES = [
    "gender",              # male / female
    "gerd_history",        # yes / no  胃食管反流病史
    "stroke_history",      # yes / no  脑卒中史
    "tube_feeding",        # yes / no  鼻饲/管饲
    "mech_ventilation",    # yes / no  机械通气
    "sedation",            # yes / no  使用镇静药
    "body_position",       # supine / semi_recumbent  体位
]

TARGET = "aspiration_risk"   # 0 = 无风险, 1 = 高风险

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# 构建预处理 + 模型 Pipeline
# ============================================================
def build_pipeline() -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",   # 处理类别不平衡
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("pre", preprocessor), ("clf", model)])


# ============================================================
# 训练
# ============================================================
def train(csv_path: str, model_out: str = "aspiration_model.joblib"):
    df = pd.read_csv(csv_path)

    missing = [c for c in ALL_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少必要列: {missing}")

    X = df[ALL_FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    # 评估
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    print("===== 模型评估 =====")
    print(classification_report(y_test, y_pred,
                                target_names=["低风险", "高风险"]))
    try:
        print(f"AUC: {roc_auc_score(y_test, y_proba):.4f}")
    except ValueError:
        # 测试集中只有一个类别时 AUC 无法计算
        pass
    print("混淆矩阵:")
    print(confusion_matrix(y_test, y_pred))

    # 特征重要性
    print("\n===== 特征重要性 (Top 10) =====")
    _print_feature_importance(pipe)

    joblib.dump(pipe, model_out)
    print(f"\n✅ 模型已保存到: {os.path.abspath(model_out)}")
    return pipe


def _print_feature_importance(pipe: Pipeline, top_k: int = 10):
    pre: ColumnTransformer = pipe.named_steps["pre"]
    clf: RandomForestClassifier = pipe.named_steps["clf"]

    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    cat_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    feature_names = NUMERIC_FEATURES + cat_names

    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:top_k]
    for i in order:
        print(f"  {feature_names[i]:30s}  {importances[i]:.4f}")


# ============================================================
# 预测
# ============================================================
def predict(model_path: str, patient: dict) -> dict:
    """
    patient: 单个病人特征 dict，键需匹配 ALL_FEATURES
    返回: {risk_label, probability, risk_level}
    """
    pipe: Pipeline = joblib.load(model_path)
    df = pd.DataFrame([patient], columns=ALL_FEATURES)
    proba = float(pipe.predict_proba(df)[0, 1])
    label = int(proba >= 0.5)

    if proba >= 0.75:
        level = "🔴 高风险"
    elif proba >= 0.4:
        level = "🟡 中风险"
    else:
        level = "🟢 低风险"

    return {
        "risk_label": label,
        "probability": proba,
        "risk_level": level,
    }

