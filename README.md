# Soil Heavy Metal

## 项目文件
| Folder    | Description |
|-----------|-------------|
| `src`     | 源代码         |
| `results` | 运行得到的统计数据   |
| `model`   | 保存训练后的模型    |
| `figures` | 运行得到的图片     |
| `data`    | 原始数据        |
| `output`  | 运行日志        |
## 运行指令
依赖包`Terminal`安装命令
```
pip install -r requirement.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```
保存运行结果`Terminal`命令
```
python main.py > output_missing_0%_TN.log 2>&1

python src/soil_heavy_metal_inversion_v2.py  # 若文件在src下

python src/soil_heavy_metal_inversion_v2.py > output\output.log  # 运行日志保存在output子文件夹
```
创建文件夹`Terminal`命令
```
mkdir folder_name -Force
```
## 代码细节
`.describe()`方法会生成以下8个统计量：

| 统计量     | 中文名称   | 说明            |
|---------|--------|---------------|
| `count` | 非空值数量  | 数据中非缺失值的个数    |
| `mean`  | 平均值    | 数据的算术平均值      |
| `std`   | 标准差    | 数据离散程度的度量     |
| `min`   | 最小值    | 数据中的最小值       |
| `25%`   | 第一四分位数 | 25%的数据小于或等于此值 |
| `50%`   | 中位数    | 50%的数据小于或等于此值 |
| `75%`   | 第三四分位数 | 75%的数据小于或等于此值 |
| `max`   | 最大值    | 数据中的最大值       |