# -*- coding: utf-8 -*-
"""
步骤1：T300/环氧单层板——从"各向异性"说起
=============================================
本项目在干什么（一句话版）：
  碳纤维复合材料不是"一种均匀材料"，而是像"钢板+胶水"一样，
  由一层层【纤维+树脂】的单层板（ply）叠出来的"千层饼"。
  工程师的核心工作不是「选材料」，而是"设计叠法"（铺层设计）——
  同样的碳纤维，0°铺和 45°铺，刚度差 18 倍；叠法不同，承力能力天差地别。

核心概念（面试必考）：
  ① 各向异性：单层板沿纤维方向（1 轴）极硬（E1=181 GPa，比钢还硬），
     垂直纤维方向（2 轴）极软（E2=10.3 GPa，跟塑料差不多）。
     原因：1 轴受力由碳纤维扛，2 轴受力只有树脂在扛。
  ② 面内工程弹性常数只有 4 个：E1、E2、ν12、G12
     （对比各向同性材料的钢只要 2 个：E、ν）。
  ③ 单层板主轴刚度矩阵 Q（2D 平面应力折减刚度）：
     Q11 = E1/(1-ν12·ν21)   Q22 = E2/(1-ν12·ν21)
     Q12 = ν12·E2/(1-ν12·ν21)   Q66 = G12
     其中 ν21 = ν12·E2/E1（互等关系）。

材料体系（经典教科书数据，T300 碳纤维/环氧，课程设计常用）：
  E1=181 GPa, E2=10.3 GPa, G12=7.17 GPa, ν12=0.28
  单层厚度 t=0.125 mm（典型预浸料）
  强度：Xt=Xc=1500 MPa（纤维方向），Yt=40 / Yc=246 MPa（垂直方向），
       S=68 MPa（面内剪切）——注意 Yt 只有 Xt 的 1/37！

本步骤做什么：
  1. 建立材料参数库
  2. 计算 Q 矩阵（后续一切计算的积木）
  3. 直观对比"顺纤维 vs 横纤维"的性能差异（各向异性入门）

运行方法（必须在 code 文件夹里运行）：
  python step1_ply.py
输出：
  ../output/ply_params.csv
  ../output/step1_各向异性对比.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT, PRINT = "../output", "../print"
for d in (OUT, PRINT):
    os.makedirs(d, exist_ok=True)

# ---------- T300/环氧单层板参数（经典教科书值） ----------
PLY = {
    "material": "T300 碳纤维 / 环氧树脂",
    "E1_GPa": 181.0,     # 纤维方向弹性模量
    "E2_GPa": 10.3,      # 垂直纤维方向弹性模量
    "G12_GPa": 7.17,     # 面内剪切模量
    "nu12": 0.28,        # 主泊松比
    "t_mm": 0.125,       # 单层厚度
    "Xt_MPa": 1500.0,    # 纤维方向拉伸强度
    "Xc_MPa": 1500.0,    # 纤维方向压缩强度
    "Yt_MPa": 40.0,      # 垂直纤维拉伸强度（树脂主导，极低！）
    "Yc_MPa": 246.0,     # 垂直纤维压缩强度
    "S_MPa": 68.0,       # 面内剪切强度
    "density": 1.60,     # g/cm3
}

E1, E2, G12, NU = PLY["E1_GPa"], PLY["E2_GPa"], PLY["G12_GPa"], PLY["nu12"]

# ---------- 互等关系与 Q 矩阵 ----------
NU21 = NU * E2 / E1                      # ν21 = ν12·E2/E1
denom = 1.0 - NU * NU21                  # 1-ν12·ν21

Q = np.array([                           # 单位 GPa
    [E1 / denom, NU * E2 / denom, 0.0],
    [NU * E2 / denom, E2 / denom, 0.0],
    [0.0, 0.0, G12],
])

# ---------- 性能对比数据 ----------
rows = [
    {"项目": "弹性模量 E (GPa)", "沿纤维 1 轴": E1, "垂直纤维 2 轴": E2,
     "各向同性对照：钢": 210.0, "各向同性对照：铝": 70.0},
    {"项目": "拉伸强度 (MPa)", "沿纤维 1 轴": PLY["Xt_MPa"],
     "垂直纤维 2 轴": PLY["Yt_MPa"], "各向同性对照：钢": 400.0,
     "各向同性对照：铝": 300.0},
    {"项目": "比模量 (GPa·cm3/g)", "沿纤维 1 轴": E1 / PLY["density"],
     "垂直纤维 2 轴": E2 / PLY["density"], "各向同性对照：钢": 210 / 7.85,
     "各向同性对照：铝": 70 / 2.7},
]
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "ply_params.csv"), index=False, encoding="utf-8-sig")

# ---------- 可视化：各向异性对比 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

labels = ["沿纤维\n(1轴)", "垂直纤维\n(2轴)", "钢", "铝"]
ax = axes[0]
modulus = [E1, E2, 210, 70]
colors = ["#1A5276", "#C0392B", "#7F8C8D", "#BDC3C7"]
bars = ax.bar(labels, modulus, color=colors, width=0.62)
for b, v in zip(bars, modulus):
    ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:g}", ha="center",
            fontsize=10, fontweight="bold")
ax.set_ylabel("弹性模量 E（GPa）", fontsize=11)
ax.set_title("模量：沿纤维堪比钢，垂直纤维像塑料", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
strength = [PLY["Xt_MPa"], PLY["Yt_MPa"], 400, 300]
bars = ax.bar(labels, strength, color=colors, width=0.62)
for b, v in zip(bars, strength):
    ax.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:g}", ha="center",
            fontsize=10, fontweight="bold")
ax.set_ylabel("拉伸强度（MPa）", fontsize=11)
ax.set_title("强度：横纤维只有纵纤维的 1/37（树脂扛拉力）", fontsize=12,
             fontweight="bold")
ax.grid(axis="y", alpha=0.3)

fig.suptitle("步骤1：T300/环氧单层板——为什么要「铺层设计」而不是「选材料」",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
for d in (OUT, PRINT):
    fig.savefig(os.path.join(d, "step1_各向异性对比.png"))
plt.close(fig)

# ---------- 结论打印 ----------
print("=" * 62)
print("步骤1：单层板参数库建立完成 → output/ply_params.csv")
print("=" * 62)
print(f"材料：{PLY['material']}，单层厚度 {PLY['t_mm']} mm，密度 {PLY['density']} g/cm3")
print("-" * 62)
print("Q 矩阵（GPa，后续所有计算的积木）：")
for r in Q:
    print("   [" + "  ".join(f"{v:8.3f}" for v in r) + "  ]")
print("-" * 62)
print("各向异性有多夸张：")
print(f"  ① E1/E2 = {E1/E2:.1f} 倍（181 vs 10.3 GPa，差一个数量级）")
print(f"  ② 纤维向比强度 = {PLY['Xt_MPa']/PLY['density']:.0f} MPa·cm3/g，"
      f"是钢（{400/7.85:.0f}）的 {PLY['Xt_MPa']/PLY['density']/(400/7.85):.1f} 倍"
      " → 航空/汽车轻量化的根本原因")
print(f"  ③ 垂直纤维拉伸强度只有 {PLY['Yt_MPa']:.0f} MPa"
      " → 单层板不能单独用，必须多方向叠起来互相补短板")
print("-" * 62)
print("结论：复合材料设计的自由度在【铺层角度和顺序】，")
print("      下一步扫描 0~90° 偏轴性能，看 45° 层为什么能扛剪切。")
