import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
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

        # 保存处理后的浓度数据
        self.data['Cd_processed'] = self.y

    def preprocess_spectral_data(self):
        """
        预处理光谱数据
        包括反射率转换和标准化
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

        # 3. 数据标准化
        print("2. 数据标准化:")
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(spectral_data)

        # 保存特征名称
        self.feature_names = list(spectral_data.columns)

        self.X = X_scaled
        print(f"处理后的特征数据形状: {self.X.shape}")
        print(f"特征数量: {len(self.feature_names)}")

    def split_data(self):
        """
        划分数据集为训练集、验证集和测试集
        比例: 4:1:1
        """
        print("\n" + "=" * 60)
        print("步骤4: 划分数据集")
        print("=" * 60)

        # 首先划分训练+验证集和测试集 (5:1)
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
            'n_estimators': 100,  # 树的数量
            'max_depth': 6,  # 树的最大深度
            'learning_rate': 0.1,  # 学习率
            'min_child_weight': 1,  # 子节点所需的最小权重和
            'subsample': 0.8,  # 训练样本的子采样比例
            'colsample_bytree': 0.8,  # 构建每棵树时列的子采样比例
            'gamma': 0,  # 节点分裂所需的最小损失函数下降值
            'reg_alpha': 0,  # L1正则化项权重
            'reg_lambda': 1,  # L2正则化项权重
            'random_state': 42,  # 随机种子
            'n_jobs': -1  # 使用所有CPU核心
        }

        print("XGBoost参数:")
        for key, value in params.items():
            print(f"{key}: {value}")

        # 创建XGBoost回归模型
        self.model = XGBRegressor(**params)

        # 训练模型
        print("\n开始训练模型...")
        self.model.fit(
            self.X_train,
            self.y_train,
            eval_set=[(self.X_val, self.y_val)],
            early_stopping_rounds=10,
            verbose=False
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
        eval_df.to_csv('results/v4_evaluation_results_Cd.csv', index=False)

        # 保存预测结果
        test_results_df = pd.DataFrame({
            '真实值': self.y_test,
            '预测值': y_test_pred,
            '残差': self.y_test - y_test_pred,
            '相对误差(%)': np.abs((self.y_test - y_test_pred) / (self.y_test + 1e-10)) * 100
        })

        test_results_df.to_csv('results/v4_test_predictions_Cd.csv', index=False)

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
        model_path = 'model/v4_XGBoost_Cd.pkl'
        joblib.dump(self.model, model_path)
        print(f"模型已保存到: {model_path}")

        # 保存标准化器
        scaler_path = 'model/v4_scaler_Cd.pkl'
        joblib.dump(self.scaler, scaler_path)
        print(f"标准化器已保存到: {scaler_path}")

        # 保存特征名称
        feature_names_path = 'model/v4_feature_names_Cd.pkl'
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

        config_path = 'model/v4_model_config_Cd.pkl'
        joblib.dump(config, config_path)
        print(f"模型配置已保存到: {config_path}")

        print("\n所有模型文件已保存到 'model/' 文件夹")

    def run_pipeline(self):
        """
        运行完整的反演管道
        """
        print("=" * 60)
        print("土壤重金属浓度反演系统 (XGBoost版本)")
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
        else:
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