import joblib
import numpy as np
import pandas as pd
import json
from soil_heavy_metal_inversion_v5 import SoilHeavyMetalInversion

def export_model_for_cpp():
    """导出模型和所有参数供C++使用"""
    
    # 1. 加载已保存的模型和参数
    model = joblib.load('model/v5_XGBoost_Cd.pkl')
    scaler = joblib.load('model/v5_scaler_Cd.pkl')
    feature_names = joblib.load('model/v5_feature_names_Cd.pkl')
    
    # 2. 获取模型参数
    model_params = model.get_params()
    
    # 3. 获取特征工程参数
    spectral_indices_formulas = {
        'NDVI': '(B8A_60m - B04_60m) / (B8A_60m + B04_60m + 1e-10)',
        'NDWI': '(B03_60m - B8A_60m) / (B03_60m + B8A_60m + 1e-10)',
        'SAVI': '1.5 * (B8A_60m - B04_60m) / (B8A_60m + B04_60m + 0.5 + 1e-10)',
        'CI': '(B04_60m - B03_60m) / (B04_60m + B03_60m + 1e-10)',
        'B11_B12_ratio': 'B11_60m / (B12_60m + 1e-10)',
        'B05_B06_ratio': 'B05_60m / (B06_60m + 1e-10)',
        'B11_B12_diff': 'B11_60m - B12_60m'
    }
    
    # 4. 导出为C++友好格式
    export_data = {
        'model_type': 'XGBoost',
        'feature_names': feature_names,
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'feature_formulas': spectral_indices_formulas,
        'required_bands': [
            'B01_60m', 'B02_60m', 'B03_60m', 'B04_60m',
            'B05_60m', 'B06_60m', 'B07_60m', 'B09_60m',
            'B11_60m', 'B12_60m', 'B8A_60m'
        ],
        'xgb_params': model_params,
        'n_features': len(feature_names)
    }
    
    # 5. 保存为JSON文件
    with open('model/model_export.json', 'w') as f:
        json.dump(export_data, f, indent=2)
    
    print(f"模型参数已导出到 model/model_export.json")
    print(f"特征数量: {len(feature_names)}")
    print(f"特征名称: {feature_names}")
    
    # 6. 导出XGBoost模型为JSON格式（C++可读取）
    model.save_model('model/xgboost_model.json')
    print("XGBoost模型已保存为JSON格式")
    
    # 7. 创建简单的测试用例
    test_case = {
        'input_features': {
            'B01_60m': 1815,
            'B02_60m': 1775,
            'B03_60m': 1965,
            'B04_60m': 2013,
            'B05_60m': 2392,
            'B06_60m': 3072,
            'B07_60m': 3313,
            'B09_60m': 3465,
            'B11_60m': 3006,
            'B12_60m': 2474,
            'B8A_60m': 3474
        },
        'expected_features_after_engineering': len(feature_names)
    }
    
    with open('model/test_case.json', 'w') as f:
        json.dump(test_case, f, indent=2)
    
    print("测试用例已保存")

if __name__ == "__main__":
    export_model_for_cpp()