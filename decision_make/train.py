"""训练入口：python -m decision_make.train"""
from decision_make.aspiration_model import train

if __name__ == "__main__":
    train(
        csv_path="decision_make/sample_data.csv",
        model_out="decision_make/aspiration_model.joblib",
    )

