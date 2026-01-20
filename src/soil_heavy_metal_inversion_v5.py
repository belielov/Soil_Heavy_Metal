import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
import joblib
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

        参数:
        data_path: 数据文件路径
        sheet_name: Excel工作表名称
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

        # 创建必要的文件夹
        self._create_folders()

    def _create_folders(self):
        """创建项目文件夹结构"""
        folders = ['data', 'src', 'model', 'results', 'output']
        for folder in folders:
            if not os.path.exists(folder):
                os.makedirs(folder)

    def load_data(self):
        """
        加载数据并进行初步检查
        """
        print("=" * 60)
        print("步骤1: 加载数据")
        print("=" * 60)

        try:
            # 读取Excel文件
            self.data = pd.read_excel(self.data_path, sheet_name=self.sheet_name)
            print(f"数据加载成功! 数据形状: {self.data.shape}")
            print(f"数据列名: {list(self.data.columns)}")

            # 显示数据基本信息
            print("\n数据前5行:")
            print(self.data.head())

            # 检查缺失值
            print(f"\n缺失值统计:")
            print(self.data.isnull().sum())

            # 如果有缺失值，进行填充
            if self.data.isnull().sum().sum() > 0:
                print("存在缺失值，使用中位数填充...")
                self.data = self.data.fillna(self.data.median())

            return True

        except Exception as e:
            print(f"数据加载失败： {e}")
            return False

    def preprocess_concentration(self):
        """
        预处理浓度数据
        包括异常值检测、正态性检验、数据变换等
        """
        print("\n" + "=" * 60)
        print("步骤2: 预处理浓度数据")
        print("=" * 60)

        # 提取浓度数据
        concentration_col = 'Cd(mg/kg)'
        if concentration_col not in self.data.columns:
            # 尝试找到包含Cd的列名
            for col in self.data.columns:
                if 'Cd' in col or 'cd' in col:
                    concentration_col = col
                    break

        self.y = self.data[concentration_col].values
        print(f"浓度数据列名: {concentration_col}")
        print(f"浓度数据形状: {self.y.shape}")
        print(f"浓度统计信息:")
        print(pd.Series(self.y).describe())

        # 1. 异常值检测（箱线图方法）
        print("\n1. 异常值检测:")
        self._detect_outliers_boxplot(self.y)

        # 2. 正态性检验
        print("\n2. 正态性检验:")
        is_normal, transformed_y = self._check_normality(self.y)

        if not is_normal:
            print("浓度数据分布严重偏斜，进行对数变换...")
            self.y = transformed_y
            print("对数变换后的浓度统计信息:")
            print(pd.Series(self.y).describe())

        # 3. 检查数据平衡性
        print("\n3. 数据平衡性检查:")
        self._check_balance(self.y)

        # 4. 保存处理后的浓度数据
        self.data['Cd_processed'] = self.y

    def _detect_outliers_boxplot(self, data):
        """
        使用箱线图检测异常值

        参数:
        data: 浓度数据数组

        返回:
        异常值索引列表
        """
        # 计算Q1, Q3和IQR
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1

        # 定义异常值边界
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # 找出异常值
        outliers_mask = (data < lower_bound) | (data > upper_bound)
        outliers_indices = np.where(outliers_mask)[0]
        outliers_values = data[outliers_mask]

        print(f"Q1: {Q1:.6f}, Q3: {Q3:.6f}, IQR: {IQR:.6f}")
        print(f"异常值边界: [{lower_bound:.6f}, {upper_bound:.6f}]")
        print(f"检测到 {len(outliers_values)} 个异常值:")

        for idx, val in zip(outliers_indices, outliers_values):
            print(f"索引 {idx}: {val:.6f}")

        # 询问用户是否要删除异常值
        response = input(f"\n是否要删除这 {len(outliers_values)} 个异常值? (y/n): ")

        if response.lower() == 'y':
            # 删除异常值
            clean_mask = ~outliers_mask
            self.data = self.data.iloc[clean_mask]
            self.y = self.y[clean_mask]
            print(f"已删除异常值，剩余样本数: {len(self.y)}")
        else:
            print("保留异常值继续处理")

        return outliers_indices

    def _check_normality(self, data):
        """
        检查数据正态性

        参数:
        data: 待检查的数据

        返回:
        is_normal: 是否正态分布
        transformed_data: 变换后的数据（如果需要变换）
        """
        try:
            from scipy import stats

            # Shapiro-Wilk正态性检验
            stat, p_value = stats.shapiro(data)
            print(f"Shapiro-Wilk检验: 统计量={stat:.4f}, p值={p_value:.4f}")

            # 设置显著性水平
            alpha = 0.05

            if p_value > alpha:
                print(f"p值({p_value:.4f}) > {alpha}，数据服从正态分布")
                return True, data
            else:
                print(f"p值({p_value:.4f}) <= {alpha}，数据不服从正态分布")

                # 进行对数变换
                # 确保所有值都是正数
                if np.min(data) <= 0:
                    offset = np.abs(np.min(data)) + 0.001
                    data_positive = data + offset
                else:
                    data_positive = data

                transformed_data = np.log(data_positive)

                # 再次检验正态性
                stat_trans, p_value_trans = stats.shapiro(transformed_data)
                print(f"对数变换后的Shapiro-Wilk检验: 统计量={stat_trans:.4f}, p值={p_value_trans:.4f}")

                if p_value_trans > alpha:
                    print("对数变换后数据服从正态分布")
                else:
                    print("对数变换后数据仍不服从正态分布，但已进行标准化处理")

                return False, transformed_data
        except ImportError:
            print("未安装scipy，跳过正态性检验")
            return True, data
        except Exception as e:
            print(f"正态性检验出错: {e}")
            return True, data

    def _check_balance(self, data):
        """
        检查数据平衡性

        参数:
        data: 浓度数据
        """
        # 将浓度数据分箱
        n_bins = 5
        bins = pd.qcut(data, q=n_bins, duplicates='drop')  # 将连续数据划分为等频区间
        bin_counts = bins.value_counts().sort_index()  # 统计每个区间内的样本数量

        print(f"浓度数据分箱分布 ({n_bins}个区间):")
        for i, (bin_range, count) in enumerate(bin_counts.items()):
            print(f"区间{i + 1}: {bin_range} - {count}个样本 ({count / len(data) * 100:.1f}%)")

        # 检查是否极度不平衡
        max_count = bin_counts.max()  # 最大区间的样本数
        min_count = bin_counts.min()  # 最小区间的样本数
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

        print(f"最大/最小箱样本比: {imbalance_ratio:.2f}")

        if imbalance_ratio > 3:
            print("警告: 数据存在不平衡问题，将在数据划分时使用分层抽样")
            self.use_stratified = True
        else:
            print("数据分布相对平衡")
            self.use_stratified = False

    def preprocess_spectral_data(self):
        """
        预处理光谱数据
        包括反射率转换、特征工程、标准化等
        """
        print("\n" + "=" * 60)
        print("步骤3: 预处理光谱数据")
        print("=" * 60)

        # 定义光谱波段列名
        spectral_bands = ['B01_60m', 'B02_60m', 'B03_60m', 'B04_60m',
                          'B05_60m', 'B06_60m', 'B07_60m', 'B09_60m',
                          'B11_60m', 'B12_60m', 'B8A_60m']

        # 1. 提取原始光谱数据
        spectral_data = self.data[spectral_bands].copy()
        print(f"原始光谱数据形状: {spectral_data.shape}")

        # 2. 反射率转换（DN值转换为反射率）
        print("\n1. 反射率转换 (DN/10000):")
        spectral_data = spectral_data / 10000.0

        # 3. 特征工程：计算光谱指数
        print("2. 特征工程: 计算光谱指数")
        spectral_data = self._calculate_spectral_indices(spectral_data)

        # 4. 数据标准化
        print("3. 数据标准化:")
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(spectral_data)

        # 保存特征名称
        self.feature_names = list(spectral_data.columns)

        self.X = X_scaled
        print(f"处理后的特征数据形状: {self.X.shape}")
        print(f"特征数量: {len(self.feature_names)}")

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
        """
        划分数据集为训练集、验证集和测试集
        比例: 4:1:1
        """
        print("\n" + "=" * 60)
        print("步骤4: 划分数据集")
        print("=" * 60)

        # 首先划分训练+验证集和测试集 (5:1)
        if self.use_stratified:
            print("使用分层抽样划分数据...")
            # 将浓度分箱用于分层
            n_bins = min(5, len(np.unique(self.y)))
            y_binned = pd.qcut(self.y, q=n_bins, labels=False, duplicates='drop')

            # 先划分训练+验证集和测试集
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(
                self.X, self.y, test_size=1 / 6, random_state=42, stratify=y_binned
            )

            # 再划分训练集和验证集
            y_temp_binned = pd.qcut(y_temp, q=n_bins, labels=False, duplicates='drop')
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp_binned
            )
        else:
            print("使用随机划分数据...")
            # 先划分训练+验证集和测试集
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(
                self.X, self.y, test_size=1 / 6, random_state=42
            )

            # 再划分训练集和验证集
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=42
            )

        print(f"训练集大小: {self.X_train.shape[0]} 样本")
        print(f"验证集大小: {self.X_val.shape[0]} 样本")
        print(f"测试集大小: {self.X_test.shape[0]} 样本")
        print(f"总样本数: {self.X_train.shape[0] + self.X_val.shape[0] + self.X_test.shape[0]}")

    def train_xgboost(self):
        """
        训练XGBoost模型
        """
        print("\n" + "=" * 60)
        print("步骤5: 训练XGBoost模型")
        print("=" * 60)

        # 定义XGBoost参数
        params = {
            'objective': 'reg:squarederror',  # 回归任务
            'n_estimators': 300,  # 树的数量
            'max_depth': 6,  # 树的最大深度
            'learning_rate': 0.1,  # 学习率
            'subsample': 0.8,  # 样本采样比例
            'colsample_bytree': 0.8,  # 特征采样比例
            'random_state': 42,  # 随机种子
            'n_jobs': -1,  # 使用所有CPU核心
            'eval_metric': 'rmse',  # 评估指标
            'reg_alpha': 0.1,  # L1正则化
            'reg_lambda': 1.0,  # L2正则化
            'min_child_weight': 3,  # 控制过拟合
            'gamma': 0  # 分裂所需的最小损失减少
        }

        print("XGBoost参数:")
        for key, value in params.items():
            print(f"{key}: {value}")

        # 创建XGBoost回归模型
        self.model = xgb.XGBRegressor(**params)

        # 训练模型
        print("\n开始训练模型...")
        self.model.fit(
            self.X_train, self.y_train,
            eval_set=[(self.X_train, self.y_train), (self.X_val, self.y_val)],
            verbose=False,
            early_stopping_rounds=20
        )

        # 在训练集和验证集上评估
        print("\n模型评估:")
        train_pred = self.model.predict(self.X_train)
        val_pred = self.model.predict(self.X_val)

        train_rmse = np.sqrt(mean_squared_error(self.y_train, train_pred))
        train_mae = mean_absolute_error(self.y_train, train_pred)
        train_r2 = r2_score(self.y_train, train_pred)

        val_rmse = np.sqrt(mean_squared_error(self.y_val, val_pred))
        val_mae = mean_absolute_error(self.y_val, val_pred)
        val_r2 = r2_score(self.y_val, val_pred)

        print(f"训练集 - RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}, R2: {train_r2:.6f}")
        print(f"验证集 - RMSE: {val_rmse:.6f}, MAE: {val_mae:.6f}, R2: {val_r2:.6f}")

    def evaluate_model(self):
        """
        在测试集上评估模型
        """
        print("\n" + "=" * 60)
        print("步骤6: 测试集评估")
        print("=" * 60)

        if self.model is None:
            print("模型未训练，无法评估")
            return

        # 在测试集上进行预测
        y_test_pred = self.model.predict(self.X_test)

        # 计算评估指标
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        test_mape = np.mean(np.abs((self.y_test - y_test_pred) / (self.y_test + 1e-10))) * 100

        print(f"测试集评估结果:")
        print(f"RMSE (均方根误差): {test_rmse:.6f}")
        print(f"MAE (平均绝对误差): {test_mae:.6f}")
        print(f"R2 (决定系数): {test_r2:.6f}")
        print(f"MAPE (平均绝对百分比误差): {test_mape:.2f}%")

        # 保存评估结果
        evaluation_results = {
            'RMSE': test_rmse,
            'MAE': test_mae,
            'R2': test_r2,
            'MAPE': test_mape,
            'test_size': len(self.y_test)
        }

        eval_df = pd.DataFrame([evaluation_results])
        eval_df.to_csv('results/v5_evaluation_results_Cd.csv', index=False)

        # 保存预测结果
        test_results_df = pd.DataFrame({
            '真实值': self.y_test,
            '预测值': y_test_pred,
            '残差': self.y_test - y_test_pred,
            '相对误差(%)': np.abs((self.y_test - y_test_pred) / (self.y_test + 1e-10)) * 100
        })

        test_results_df.to_csv('results/v5_test_predictions_Cd.csv', index=False)

        return evaluation_results

    def save_model(self):
        """
        保存训练好的模型
        """
        print("\n" + "=" * 60)
        print("步骤7: 保存模型")
        print("=" * 60)

        if self.model is None:
            print("模型未训练，无法保存")
            return

        # 保存模型
        model_path = 'model/v5_XGBoost_Cd.pkl'
        joblib.dump(self.model, model_path)
        print(f"模型已保存到: {model_path}")

        # 保存标准化器
        scaler_path = 'model/v5_scaler_Cd.pkl'
        joblib.dump(self.scaler, scaler_path)
        print(f"标准化器已保存到: {scaler_path}")

        # 保存特征名称
        feature_names_path = 'model/v5_feature_names_Cd.pkl'
        joblib.dump(self.feature_names, feature_names_path)
        print(f"特征名称已保存到: {feature_names_path}")

        # 保存模型配置信息
        config = {
            'model_type': 'XGBoost',
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'creation_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_shape': {
                'train': self.X_train.shape,
                'val': self.X_val.shape,
                'test': self.X_test.shape
            }
        }

        config_path = 'model/v5_model_config_Cd.pkl'
        joblib.dump(config, config_path)
        print(f"模型配置已保存到: {config_path}")

        print("\n所有模型文件已保存到 'model/' 文件夹")

    def run_pipeline(self):
        """
        运行完整的反演管道
        """
        print("=" * 60)
        print("土壤重金属浓度反演系统")
        print("=" * 60)

        # 执行所有步骤
        steps = [
            ("加载数据", self.load_data),
            ("预处理浓度数据", self.preprocess_concentration),
            ("预处理光谱数据", self.preprocess_spectral_data),
            ("划分数据集", self.split_data),
            ("训练XGBoost模型", self.train_xgboost),
            ("评估模型", self.evaluate_model),
            ("保存模型", self.save_model)
        ]

        for step_name, step_func in steps:
            print(f"\n>>> 正在执行: {step_name}")
            try:
                success = step_func()
                if success is not None and not success:
                    print(f"步骤 '{step_name}' 执行失败，终止管道")
                    break
            except Exception as e:
                print(f"步骤 '{step_name}' 执行出错: {e}")
                import traceback
                traceback.print_exc()
                break
        else:  # 只有当循环正常完成（没有被 break 中断）时才会执行
            print("\n" + "=" * 60)
            print("反演管道执行完成!")
            print("=" * 60)


# 主程序入口
if __name__ == "__main__":
    # 创建反演系统实例
    inversion_system = SoilHeavyMetalInversion(
        data_path='data/dataset.xls',
        sheet_name='Sheet8'
    )

    # 运行完整的反演管道
    inversion_system.run_pipeline()