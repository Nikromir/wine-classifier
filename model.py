import joblib
import numpy as np

WINE_INFO = {
    0: {
        "name": "Barolo",
        "ru_name": "Бароло",
        "description": "Самый знаменитый и дорогой сорт. Насыщенный, мощный, с высоким содержанием танинов."
    },
    1: {
        "name": "Grignolino",
        "ru_name": "Гриньолино",
        "description": "Более лёгкое вино, с выраженной кислинкой и цветочным ароматом."
    },
    2: {
        "name": "Barbera",
        "ru_name": "Барбера",
        "description": "Самое популярное и доступное. Яркое, сочное, с высокой кислотностью."
    }
}

class Predictor:
    def __init__(self):
        self.model = joblib.load('wine_model.joblib')
        meta = joblib.load('wine_metadata.joblib')
        self.feature_names = meta['feature_names']

    def predict(self, features_list):
        data = np.array([features_list])
        pred_idx = int(self.model.predict(data)[0])
        proba = self.model.predict_proba(data)[0]

        wine_data = WINE_INFO.get(pred_idx, {"name": "Unknown", "ru_name": "Неизвестно", "description": ""})
        
        probabilities = {}
        for i in range(3):
            label = WINE_INFO.get(i, {"ru_name": f"Class_{i}"})["ru_name"]
            probabilities[label] = float(proba[i])
        
        return {
            'class_idx': pred_idx,
            'class_name': wine_data["name"],
            'class_ru': wine_data["ru_name"],
            'description': wine_data["description"],
            'confidence': float(proba[pred_idx]),
            'probabilities': probabilities
        }