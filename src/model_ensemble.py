import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 导入集成模型所需的库
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.svm import SVR
import xgboost as xgb
from sklearn.cross_decomposition import PLSRegression

import warnings
import os

warnings.filterwarnings('ignore')

class SoilHeavyMetalInversion:
    """
    土壤重金属浓度反演类 (Stacking Ensemble版)
    Level 0: RF, SVM, XGBoost
    Level 1: PLSR
    """

    def __init__(self, data_path='data/dataset.xls', sheet_name='Sheet8'):
        self.data_path = data_path
        self.sheet_name = sheet_name
        self.data = None
        self.X = None
        self.y = None
        self.X_train, self.X_val, self.X_test = None, None, None
        self.y_train, self.y_val, self.y_test = None, None, None
        self.scaler = None
        self.model = None
        self.feature_names = None
        self.use_stratified = False 
        self.y_is_log_transformed = False
        self._create_folders()

    def _create_folders(self):
        folders = ['data']
        for folder in folders:
            if not os.path.exists(folder):
                os.makedirs(folder)

    def load_data(self):
        print("=" * 60)
        print("步骤1: 加载数据")
        print("=" * 60)
        try:
            self.data = pd.read_excel(self.data_path, sheet_name=self.sheet_name)
            print(f"数据加载成功! 形状: {self.data.shape}")
            if self.data.isnull().sum().sum() > 0:
                self.data = self.data.fillna(self.data.median())
            return True
        except Exception as e:
            print(f"数据加载失败： {e}")
            return False

    def preprocess_concentration(self):
        print("\n" + "=" * 60)
        print("步骤2: 预处理浓度数据")
        print("=" * 60)
        concentration_col = 'Cr_F4(mg/kg)' 
        
        self.y = self.data[concentration_col].values
        self._detect_outliers_boxplot(self.y)
        is_normal, transformed_y = self._check_normality(self.y)
        if not is_normal:
            print("数据偏斜，进行对数变换...")
            self.y = transformed_y
            self.y_is_log_transformed = True
        self._check_balance(self.y)

    def _detect_outliers_boxplot(self, data):
        Q1, Q3 = np.percentile(data, 25), np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        outliers_mask = (data < lower_bound) | (data > upper_bound)
        response = input(f"\n检测到 {np.sum(outliers_mask)} 个异常值，是否删除? (y/n): ")
        if response.lower() == 'y':
            self.data = self.data.iloc[~outliers_mask]
            self.y = self.y[~outliers_mask]
            print(f"已删除，剩余样本: {len(self.y)}")

    def _check_normality(self, data):
        from scipy import stats
        try:
            stat, p_value = stats.shapiro(data)
            if p_value <= 0.05:
                offset = np.abs(np.min(data)) + 0.001 if np.min(data) <= 0 else 0
                return False, np.log(data + offset)
            return True, data
        except:
            return True, data

    def _check_balance(self, data):
        bins = pd.qcut(data, q=5, duplicates='drop')
        imbalance_ratio = bins.value_counts().max() / bins.value_counts().min()
        self.use_stratified = imbalance_ratio > 3

    def preprocess_spectral_data(self):
        print("\n" + "=" * 60)
        print("步骤3: 预处理光谱数据")
        print("=" * 60)
        spectral_bands = ['B01_60m', 'B02_60m', 'B03_60m', 'B04_60m', 'B05_60m', 'B06_60m', 'B07_60m', 'B09_60m', 'B11_60m', 'B12_60m', 'B8A_60m']
        spectral_data = self.data[spectral_bands].copy() / 10000.0
        spectral_data = self._calculate_spectral_indices(spectral_data)
        self.scaler = StandardScaler()
        self.X = self.scaler.fit_transform(spectral_data)
        self.feature_names = list(spectral_data.columns)

    def _calculate_spectral_indices(self, spectral_data):
        spectral_data = spectral_data.clip(lower=0.001)
        if 'B8A_60m' in spectral_data.columns and 'B04_60m' in spectral_data.columns:
            spectral_data['NDVI'] = (spectral_data['B8A_60m'] - spectral_data['B04_60m']) / (spectral_data['B8A_60m'] + spectral_data['B04_60m'] + 1e-10)
            L = 0.5
            spectral_data['SAVI'] = (1 + L) * (spectral_data['B8A_60m'] - spectral_data['B04_60m']) / (spectral_data['B8A_60m'] + spectral_data['B04_60m'] + L + 1e-10)
        if 'B03_60m' in spectral_data.columns and 'B8A_60m' in spectral_data.columns:
            spectral_data['NDWI'] = (spectral_data['B03_60m'] - spectral_data['B8A_60m']) / (spectral_data['B03_60m'] + spectral_data['B8A_60m'] + 1e-10)
        if 'B04_60m' in spectral_data.columns and 'B03_60m' in spectral_data.columns:
            spectral_data['CI'] = (spectral_data['B04_60m'] - spectral_data['B03_60m']) / (spectral_data['B04_60m'] + spectral_data['B03_60m'] + 1e-10)
        if 'B11_60m' in spectral_data.columns and 'B12_60m' in spectral_data.columns:
            spectral_data['B11_B12_ratio'] = spectral_data['B11_60m'] / (spectral_data['B12_60m'] + 1e-10)
            spectral_data['B11_B12_diff'] = spectral_data['B11_60m'] - spectral_data['B12_60m']
        if 'B05_60m' in spectral_data.columns and 'B06_60m' in spectral_data.columns:
            spectral_data['B05_B06_ratio'] = spectral_data['B05_60m'] / (spectral_data['B06_60m'] + 1e-10)
        return spectral_data

    def split_data(self):
        print("\n" + "=" * 60)
        print("步骤4: 划分数据集")
        print("=" * 60)
        stratify_col = pd.qcut(self.y, q=min(5, len(np.unique(self.y))), labels=False, duplicates='drop') if self.use_stratified else None
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(self.X, self.y, test_size=1/6, random_state=42, stratify=stratify_col)
        
        stratify_temp = pd.qcut(y_temp, q=min(5, len(np.unique(y_temp))), labels=False, duplicates='drop') if self.use_stratified else None
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42, stratify=stratify_temp)

    def train_ensemble(self):
        """训练 Stacking 集成模型"""
        print("\n" + "=" * 60)
        print("步骤5: 训练 Stacking 集成模型 (RF+SVM+XGB -> PLSR)")
        print("=" * 60)

        params = {
            'objective': 'reg:squarederror', 'n_estimators': 300, 'max_depth': 6,
            'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'random_state': 42, 'n_jobs': -1, 'eval_metric': 'rmse',
            'reg_alpha': 0.1, 'reg_lambda': 1.0, 'min_child_weight': 3, 'gamma': 0
        }

        # Level 0 基学习器
        estimators = [
            ('rf', RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        )),
            ('svm', SVR(kernel='rbf', C=10.0, gamma='scale', epsilon=0.1)),
            ('xgb', xgb.XGBRegressor(**params))
        ]

        # Level 1 元学习器
        final_estimator = PLSRegression(n_components=3, scale=False)

        # 构建 Stacking Regressor
        self.model = StackingRegressor(
            estimators=estimators,
            final_estimator=final_estimator,
            n_jobs=-1,
            passthrough=False # Level 1只接收Level 0的预测值
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("集成模型训练完成。")

    def evaluate_model(self):
        print("\n" + "=" * 60)
        print("步骤6: 测试集评估 (原始单位: mg/kg)")
        print("=" * 60)
        y_pred_trans = self.model.predict(self.X_test)
        
        if self.y_is_log_transformed:
            y_true = np.exp(self.y_test)
            y_pred = np.exp(y_pred_trans)
        else:
            y_true = self.y_test
            y_pred = y_pred_trans

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

        print(f"R2  : {r2:.6f}")
        print(f"MAE : {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"MAPE: {mape:.2f}%")

    def run_pipeline(self):
        print("土壤重金属浓度反演系统 (集成模型版)")
        steps = [
            ("加载数据", self.load_data),
            ("预处理浓度数据", self.preprocess_concentration),
            ("预处理光谱数据", self.preprocess_spectral_data),
            ("划分数据集", self.split_data),
            ("训练集成模型", self.train_ensemble),
            ("评估模型", self.evaluate_model)
        ]
        for name, func in steps:
            print(f"\n>>> 正在执行: {name}")
            if func() == False: break
        print("\n管道执行完成！")

if __name__ == "__main__":
    inversion_system = SoilHeavyMetalInversion(data_path='data/dataset.xls', sheet_name='Sheet10')
    inversion_system.run_pipeline()