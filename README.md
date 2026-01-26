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
## 环境配置记录与故障排除

本项目基于 Python 3.10 开发，用于**土壤重金属 (Soil Heavy Metals)** 数据分析。在搭建 Conda 环境过程中遇到了典型的 Windows 路径与 Conda 初始化冲突问题，特此记录解决方案。

---

### 🛠 开发环境
* **操作系统**: Windows 11 / PowerShell
* **包管理工具**: Anaconda / Conda
* **Python 版本**: 3.10
* **虚拟环境名称**: `HMs`

---

### 🚨 遇到问题及原因分析

#### 1. CondaVerificationError (包损坏)
* **现象**: 创建环境时提示 `tk` 包损坏，缺少 `tclsh.exe`。
* **原因**: 网络异常导致下载的安装包缓存不完整。

#### 2. CondaError: Run 'conda init' (激活失效)
* **现象**: 运行 `conda activate HMs` 报错，且提示需要先运行 `conda init`。
* **原因**: PowerShell 权限受限，且系统 `PATH` 变量格式不规范，导致 Conda 脚本无法注入。

#### 3. UnexpectedToken (解析错误)
* **现象**: 报错 `表达式或语句中包含意外的标记 'C:\WINDOWS\System32\WindowsPowerShell\v1.0'`。
* **原因**: 系统环境变量中存在“多路径合一”的错误写法（多路径写在同一行并混用分号），导致 PowerShell 无法正常解析。

---

### 💡 最终解决方案
#### Step 1: 清理损坏缓存
强制清除下载失败的残留包：
```powershell
conda clean --all -y
```
#### Step 2: 修复系统环境变量 (关键)
1. 打开**系统环境变量编辑**窗口。
2. 检查`Path`变量，确保**每一行只有一个路径**。
3. **纠错**: 将包含 `WindowsPowerShell\v1.0;%JAVA_HOME%...` 的单行拆分为独立的多行，并去掉末尾多余的分号。
#### Step 3: 解放脚本执行权限
以管理员身份运行 PowerShell，执行以下命令允许 Conda 脚本运行：
```PowerShell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
#### Step 4: 重新初始化并重启
1. 在终端执行初始化：
```PowerShell
conda init
```
2. **重启 VS Code 终端**（点击垃圾桶图标杀掉进程并新建）。
3. 看到命令行前缀出现 `(base)` 后，激活目标环境：
```PowerShell
conda activate HMs
```