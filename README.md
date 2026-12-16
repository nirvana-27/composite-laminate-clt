# 项目E：碳纤维复合材料层合板铺层设计与强度校核（CLT + Tsai-Wu）

> Python 复合材料力学 · 经典层合板理论（CLT）· Tsai-Wu 失效准则 · 铺层比例优化

## 这个项目在干什么

本项目用 Python 从零实现商用有限元软件复合材料模块背后的理论闭环：

```
单层板刚度Q → 偏轴变换Q̄ → 层合板ABD（CLT） → 等效工程常数
                                                    ↓
                     Tsai-Wu逐层强度校核 → 首层失效FPF → 0°铺层比例优化
```

## 核心理论

1. **各向异性**：E1=181 GPa（纤维向）vs E2=10.3 GPa（垂直向），差 17.6 倍
2. **偏轴变换**：Q̄ = T⁻¹QT；转 30° 模量只剩 36%——单层板偏轴几乎不可用
3. **CLT**：A=ΣQ̄ₖtₖ（面内）、B=ΣQ̄ₖtₖz̄ₖ（耦合，对称铺层 B=0 防翘曲）、D（弯曲）
4. **Tsai-Wu 准则**：F1σ1+F2σ2+F11σ1²+F22σ2²+F66τ12²+2F12σ1σ2=1
5. **强度比 R 必须解二次方程**（易错点）：R=(−L+√(L²+4Q))/(2Q)，不是 1/F 也不是 1/√F

## 快速开始

```bash
# 1. 准备 Python 环境（3.10+，需 numpy/pandas/matplotlib）
pip install numpy pandas matplotlib

# 2. 进入 code 目录，依次跑四步
cd code
python step1_ply.py        # 单层板参数 + Q矩阵 + 各向异性对比
python step2_offaxis.py    # 偏轴性能扫描 0~90°
python step3_clt.py        # CLT：四种铺层等效工程常数
python step4_failure.py    # Tsai-Wu 逐层校核 + 0° 比例优化
```

每步输出 CSV 到 `output/`，图表同时输出到 `output/` 和 `print/`。

## 输出文件

| 文件 | 含义 |
|------|------|
| `output/ply_params.csv` | 单层板参数 + 与钢/铝的性能对比 |
| `output/offaxis.csv` | 偏轴模量 E_x(θ) 关键角度表 |
| `output/laminate_compare.csv` | 四种铺层等效常数（含对称性 B=0 检验） |
| `output/failure_scan.csv` | 0° 比例 0~100% 的 FPF 强度扫描 |
| `output/结论摘要.txt` | 面试数字速记 |
| `print/step4_强度校核与0度比例优化.png` | **核心展示图**（强度-刚度权衡） |

## 材料（T300/碳纤维/环氧，教科书经典数据）

| 参数 | 值 | 参数 | 值 |
|------|------|------|------|
| E1 | 181 GPa | Xt/Xc | 1500/1500 MPa |
| E2 | 10.3 GPa | Yt/Yc | 40/246 MPa |
| G12 | 7.17 GPa | S12 | 68 MPa |
| ν12 | 0.28 | 单层厚 | 0.125 mm |

## 工程场景

商用车复合材料覆盖件/电池箱上盖轻量化（衔接整车厂新能源产线实习见闻）：
受面内拉压+剪切混合载荷，0° 层扛拉压、±45 层供剪切刚度、90° 层防横向开裂，
对称铺层防翘曲，FPF 用于耐久性/密封性校核。
