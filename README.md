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
```python
python main.py > output_missing_0%_TN.log 2>&1

python src/soil_heavy_metal_inversion_v2.py  # 若文件在src下

python src/soil_heavy_metal_inversion_v2.py > output\output.log  # 运行日志保存在output子文件夹
```
创建文件夹`Terminal`命令
```
mkdir folder_name -Force
```
`conda`命令
```python
conda create -n HMs python=3.10  # 虚拟环境创建命令

conda create -n HMs python=3.10 -y  # y参数表示自动确认所有提示

conda create -n HMs python=3.10 pip numpy pandas matplotlib -y  # 创建并安装包

conda activate HMs  # 激活环境

conda deactivate  # 退出环境

conda env list  # 查看已创建的所有conda环境

conda env remove -n HMs  # 删除环境
```
`cmd`运行`C++`命令
```python
d: && cd C_code\HMs  # 进入项目目录

dir  # 查看文件夹

g++ --version  # 查看编译器版本

# g++：GNU C++ 编译器，用于编译C++代码
# -std=c++11：编译器选项，指定使用 C++11 标准
# main.cpp：主源文件，通常包含 main() 函数
# HeavyMetalPredictor.cpp：另一个源文件，与 main.cpp 一起编译链接
# -o：指定输出文件名
# HM_Predictor.exe：生成的可执行文件名
g++ -std=c++11 main.cpp HeavyMetalPredictor.cpp -o HM_Predictor.exe  # 编译

HM_Predictor.exe  # 运行程序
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