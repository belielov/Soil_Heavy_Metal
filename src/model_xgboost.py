import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
import os

warnings.filterwarnings('ignore')

class SoilHeavyMetalInversion:
    """
    土壤重金属浓度反演类
    使用哨兵2号光谱数据反演Cd浓度
    """

    def __init__(self, data_path='data/dataset.xls', sheet_name='Sheet8'):
        """
        初始化反演模型
        """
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
        self.use_stratified = False  # 是否使用分层抽样
        self.y_is_log_transformed = False # 记录是否进行了对数变换

        # 文件夹创建
        self._create_folders()

    def _create_folders(self):
        """创建项目文件夹结构"""
        folders = ['data']
        for folder in folders:
            if not os.path.exists(folder):
                os.makedirs(folder)

    def load_data(self):
        """加载数据并进行初步检查"""
        print("=" * 60)
        print("步骤1: 加载数据")
        print("=" * 60)

        try:
            self.data = pd.read_excel(self.data_path, sheet_name=self.sheet_name)
            print(f"数据加载成功! 数据形状: {self.data.shape}")
            print(f"数据列名: {list(self.data.columns)}")
            print("\n数据前5行:")
            print(self.data.head())
            print(f"\n缺失值统计:")
            print(self.data.isnull().sum())

            if self.data.isnull().sum().sum() > 0:
                print("存在缺失值，使用中位数填充...")
                self.data = self.data.fillna(self.data.median())
            return True
        except Exception as e:
            print(f"数据加载失败： {e}")
            return False

    def preprocess_concentration(self):
        """预处理浓度数据"""
        print("\n" + "=" * 60)
        print("步骤2: 预处理浓度数据")
        print("=" * 60)

        concentration_col = 'Cr_F4(mg/kg)'

        self.y = self.data[concentration_col].values
        print(f"浓度数据列名: {concentration_col}")
        print(f"浓度统计信息:")
        print(pd.Series(self.y).describe())

        # 1. 异常值检测
        print("\n1. 异常值检测:")
        self._detect_outliers_boxplot(self.y)

        # 2. 正态性检验
        print("\n2. 正态性检验:")
        is_normal, transformed_y = self._check_normality(self.y)

        if not is_normal:
            print("浓度数据分布严重偏斜，进行对数变换...")
            self.y = transformed_y
            self.y_is_log_transformed = True # 标记已变换
            print("对数变换后的浓度统计信息:")
            print(pd.Series(self.y).describe())

        # 3. 检查数据平衡性
        print("\n3. 数据平衡性检查:")
        self._check_balance(self.y)
        self.data['Cr_F4_processed'] = self.y

    def _detect_outliers_boxplot(self, data):
        """使用箱线图检测异常值"""
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers_mask = (data < lower_bound) | (data > upper_bound)
        outliers_indices = np.where(outliers_mask)[0]
        outliers_values = data[outliers_mask]

        print(f"异常值边界: [{lower_bound:.6f}, {upper_bound:.6f}]")
        print(f"检测到 {len(outliers_values)} 个异常值")

        response = input(f"\n是否要删除这 {len(outliers_values)} 个异常值? (y/n): ")
        if response.lower() == 'y':
            clean_mask = ~outliers_mask
            self.data = self.data.iloc[clean_mask]
            self.y = self.y[clean_mask]
            print(f"已删除，剩余样本数: {len(self.y)}")
        else:
            print("保留异常值继续处理")
        return outliers_indices

    def _check_normality(self, data):
        """检查数据正态性"""
        try:
            from scipy import stats
            stat, p_value = stats.shapiro(data)
            print(f"Shapiro-Wilk检验: p值={p_value:.4f}")
            if p_value <= 0.05:
                offset = np.abs(np.min(data)) + 0.001 if np.min(data) <= 0 else 0
                return False, np.log(data + offset)
            return True, data
        except:
            return True, data

    def _check_balance(self, data):
        """检查数据平衡性"""
        n_bins = 5
        bins = pd.qcut(data, q=n_bins, duplicates='drop')
        bin_counts = bins.value_counts().sort_index()
        imbalance_ratio = bin_counts.max() / bin_counts.min() if bin_counts.min() > 0 else float('inf')
        print(f"最大/最小箱样本比: {imbalance_ratio:.2f}")
        self.use_stratified = imbalance_ratio > 3

    def preprocess_spectral_data(self):
        """预处理光谱数据"""
        print("\n" + "=" * 60)
        print("步骤3: 预处理光谱数据")
        print("=" * 60)

        spectral_bands = ['B01_60m', 'B02_60m', 'B03_60m', 'B04_60m',
                          'B05_60m', 'B06_60m', 'B07_60m', 'B09_60m',
                          'B11_60m', 'B12_60m', 'B8A_60m']

        spectral_data = self.data[spectral_bands].copy()
        print("\n1. 反射率转换 (DN/10000):")
        spectral_data = spectral_data / 10000.0

        print("2. 特征工程: 计算光谱指数")
        spectral_data = self._calculate_spectral_indices(spectral_data)

        print("3. 数据标准化:")
        self.scaler = StandardScaler()
        self.X = self.scaler.fit_transform(spectral_data)
        self.feature_names = list(spectral_data.columns)
        print(f"处理后的特征数据形状: {self.X.shape}")
    
    def _calculate_spectral_indices(self, spectral_data):
        """
        计算光谱指数

        参数:
        spectral_data: 光谱数据DataFrame

        返回:
        包含原始波段和光谱指数的DataFrame
        """
        # 确保所有值都是正数
        spectral_data = spectral_data.clip(lower=0.001)

        # 计算常见光谱指数
        # 1. NDVI (归一化植被指数)
        if 'B8A_60m' in spectral_data.columns and 'B04_60m' in spectral_data.columns:
            spectral_data['NDVI'] = (spectral_data['B8A_60m'] - spectral_data['B04_60m']) / \
                                    (spectral_data['B8A_60m'] + spectral_data['B04_60m'] + 1e-10)

        # 2. NDWI (归一化水体指数)
        if 'B03_60m' in spectral_data.columns and 'B8A_60m' in spectral_data.columns:
            spectral_data['NDWI'] = (spectral_data['B03_60m'] - spectral_data['B8A_60m']) / \
                                    (spectral_data['B03_60m'] + spectral_data['B8A_60m'] + 1e-10)

        # 3. SAVI (土壤调节植被指数)
        if 'B8A_60m' in spectral_data.columns and 'B04_60m' in spectral_data.columns:
            L = 0.5  # 土壤调节参数
            spectral_data['SAVI'] = (1 + L) * (spectral_data['B8A_60m'] - spectral_data['B04_60m']) / \
                                    (spectral_data['B8A_60m'] + spectral_data['B04_60m'] + L + 1e-10)

        # 4. CI (颜色指数)
        if 'B04_60m' in spectral_data.columns and 'B03_60m' in spectral_data.columns:
            spectral_data['CI'] = (spectral_data['B04_60m'] - spectral_data['B03_60m']) / \
                                  (spectral_data['B04_60m'] + spectral_data['B03_60m'] + 1e-10)

        # 5. 波段比值特征
        if 'B11_60m' in spectral_data.columns and 'B12_60m' in spectral_data.columns:
            spectral_data['B11_B12_ratio'] = spectral_data['B11_60m'] / (spectral_data['B12_60m'] + 1e-10)

        if 'B05_60m' in spectral_data.columns and 'B06_60m' in spectral_data.columns:
            spectral_data['B05_B06_ratio'] = spectral_data['B05_60m'] / (spectral_data['B06_60m'] + 1e-10)

        # 6. 波段差分特征
        if 'B11_60m' in spectral_data.columns and 'B12_60m' in spectral_data.columns:
            spectral_data['B11_B12_diff'] = spectral_data['B11_60m'] - spectral_data['B12_60m']

        print(f"添加了 {len(spectral_data.columns) - 11} 个光谱指数特征")
        print(f"最终特征: {list(spectral_data.columns)}")

        return spectral_data

    def split_data(self):
        """划分数据集"""
        print("\n" + "=" * 60)
        print("步骤4: 划分数据集")
        print("=" * 60)

        if self.use_stratified:
            print("使用分层抽样划分数据...")
            n_bins = min(5, len(np.unique(self.y)))
            y_binned = pd.qcut(self.y, q=n_bins, labels=False, duplicates='drop')
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(self.X, self.y, test_size=1/6, random_state=42, stratify=y_binned)
            y_temp_binned = pd.qcut(y_temp, q=n_bins, labels=False, duplicates='drop')
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp_binned)
        else:
            print("使用随机划分数据...")
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(self.X, self.y, test_size=1/6, random_state=42)
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

        print(f"训练集: {self.X_train.shape[0]}, 验证集: {self.X_val.shape[0]}, 测试集: {self.X_test.shape[0]}")

    def train_xgboost(self):
        """训练XGBoost模型"""
        print("\n" + "=" * 60)
        print("步骤5: 训练XGBoost模型")
        print("=" * 60)

        params = {
            'objective': 'reg:squarederror', 'n_estimators': 300, 'max_depth': 6,
            'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'random_state': 42, 'n_jobs': -1, 'eval_metric': 'rmse',
            'reg_alpha': 0.1, 'reg_lambda': 1.0, 'min_child_weight': 3, 'gamma': 0
        }

        self.model = xgb.XGBRegressor(**params)
        self.model.fit(self.X_train, self.y_train, eval_set=[(self.X_val, self.y_val)], verbose=False, early_stopping_rounds=20)
        print("模型训练完成。")

    def evaluate_model(self):
        """
        在测试集上评估模型（原始单位 mg/kg）
        """
        print("\n" + "=" * 60)
        print("步骤6: 测试集评估 (原始单位: mg/kg)")
        print("=" * 60)

        y_test_pred_trans = self.model.predict(self.X_test)

        # 还原回原始单位 mg/kg
        if self.y_is_log_transformed:
            y_true_real = np.exp(self.y_test)
            y_pred_real = np.exp(y_test_pred_trans)
        else:
            y_true_real = self.y_test
            y_pred_real = y_test_pred_trans

        # 在原始单位上计算指标
        test_rmse = np.sqrt(mean_squared_error(y_true_real, y_pred_real))
        test_mae = mean_absolute_error(y_true_real, y_pred_real)
        test_r2 = r2_score(y_true_real, y_pred_real)
        test_mape = np.mean(np.abs((y_true_real - y_pred_real) / (y_true_real + 1e-10))) * 100

        print(f"测试集评估结果 (mg/kg):")
        print(f"R2  : {test_r2:.6f}")
        print(f"MAE : {test_mae:.6f}")
        print(f"RMSE: {test_rmse:.6f}")
        print(f"MAPE: {test_mape:.2f}%")

    def run_pipeline(self):
        """运行反演管道"""
        print("=" * 60)
        print("土壤重金属浓度反演系统")
        print("=" * 60)

        steps = [
            ("加载数据", self.load_data),
            ("预处理浓度数据", self.preprocess_concentration),
            ("预处理光谱数据", self.preprocess_spectral_data),
            ("划分数据集", self.split_data),
            ("训练XGBoost模型", self.train_xgboost),
            ("评估模型", self.evaluate_model)
        ]

        for step_name, step_func in steps:
            print(f"\n>>> 正在执行: {step_name}")
            if step_func() == False: break
        print("\n管道执行完成！")

if __name__ == "__main__":
    inversion_system = SoilHeavyMetalInversion(data_path='data/dataset.xls', sheet_name='Sheet10')
    inversion_system.run_pipeline()