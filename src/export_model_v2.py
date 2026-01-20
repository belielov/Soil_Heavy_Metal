import joblib
import json
import xgboost as xgb
import os

# 1. 确保路径存在
if not os.path.exists('model'):
    os.makedirs('model')

print("正在加载模型和标准化器...")

try:
    # 2. 加载之前 Python 训练生成的 pkl 文件
    # 注意：请确保这些文件名与你 v5 脚本中保存的文件名一致
    model = joblib.load('model/v5_XGBoost_Cd.pkl')
    scaler = joblib.load('model/v5_scaler_Cd.pkl')

    # 3. 导出 XGBoost 模型为 JSON 格式 (C++ 通用)
    model.save_model("model/v5_xgb_model.json")
    print("成功导出: model/v5_xgb_model.json")

    # 4. 导出标准化参数 (均值 mean 和 缩放系数 scale)
    scaler_params = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist()
    }
    with open("model/scaler_params.json", "w") as f:
        json.dump(scaler_params, f)
    print("成功导出: model/scaler_params.json")

    print("\n导出完成！现在你可以使用 C++ 代码读取这些文件了。")

except FileNotFoundError as e:
    print(f"错误：找不到模型文件，请先运行主训练程序。详情: {e}")
except Exception as e:
    print(f"发生错误: {e}")