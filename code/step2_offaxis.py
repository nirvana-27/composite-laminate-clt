# -*- coding: utf-8 -*-
"""
步骤2：偏轴性能——纤维方向转个角度，性能怎么变？
=================================================
本步骤做什么：
  单层板的纤维如果与受力方向呈 θ 角（"偏轴"），模量 E_x(θ) 怎么变？
  这是理解"为什么铺层要 0/90/±45 搭配"的关键一步。

核心公式（坐标变换，CLT 的第二块积木）：
  ① 变换刚度矩阵 Q̄(θ)：把材料主轴(1,2)的 Q 旋转到结构坐标(x,y)
     Q̄ = T⁻¹ · Q · T   （T 为应力转换矩阵）
     展开（m=cosθ, n=sinθ）：
       Q̄11 = Q11·m⁴ + 2(Q12+2Q66)·m²n² + Q22·n⁴
       Q̄22 = Q11·n⁴ + 2(Q12+2Q66)·m²n² + Q22·m⁴
       Q̄12 = (Q11+Q22-4Q66)·m²n² + Q12·(m⁴+n⁴)
       Q̄66 = (Q11+Q22-2Q12-2Q66)·m²n² + Q66·(m⁴+n⁴)
  ② 偏轴模量：E_x(θ) = 1 / [Q̄(θ)⁻¹]₁₁
     —— 先把 Q̄ 求逆得到柔度，取第一个对角元的倒数。

工程直觉（先记住结论，公式是证明）：
  ① θ=0°：E_x = 181 GPa（纤维全扛力）
  ② θ=90°：E_x = 10.3 GPa（只剩树脂扛力）
  ③ θ=45°：E_x ≈ 15~20 GPa，虽然模量低，但 ±45° 叠在一起时
     剪切模量极高（下一步揭晓）——这是"45° 层抗剪"的伏笔。
  ④ 偏轴拉伸还伴随"拉剪耦合"（拉它它会歪），所以单层板偏轴几乎不能单独用。

运行方法（在 code 文件夹里）：
  python step2_offaxis.py
输出：
  ../output/offaxis.csv
  ../output/step2_偏轴性能曲线.png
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

# ---------- T300/环氧参数（与 step1 一致） ----------
E1, E2, G12, NU = 181.0, 10.3, 7.17, 0.28
NU21 = NU * E2 / E1
denom = 1.0 - NU * NU21
Q = np.array([
    [E1 / denom, NU * E2 / denom, 0.0],
    [NU * E2 / denom, E2 / denom, 0.0],
    [0.0, 0.0, G12],
])


def q_bar(theta_deg):
    """把主轴 Q 旋转 theta 角得到偏轴刚度矩阵 Q̄（单位 GPa）。"""
    th = np.radians(theta_deg)
    m, n = np.cos(th), np.sin(th)
    m2, n2, m2n2 = m * m, n * n, m * n * m * n
    m4, n4 = m2 * m2, n2 * n2
    Q11, Q22, Q12, Q66 = Q[0, 0], Q[1, 1], Q[0, 1], Q[2, 2]
    qb = np.zeros((3, 3))
    qb[0, 0] = Q11 * m4 + 2 * (Q12 + 2 * Q66) * m2n2 + Q22 * n4
    qb[1, 1] = Q11 * n4 + 2 * (Q12 + 2 * Q66) * m2n2 + Q22 * m4
    qb[0, 1] = (Q11 + Q22 - 4 * Q66) * m2n2 + Q12 * (m4 + n4)
    qb[1, 0] = qb[0, 1]
    qb[2, 2] = (Q11 + Q22 - 2 * Q12 - 2 * Q66) * m2n2 + Q66 * (m4 + n4)
    return qb


def ex_offaxis(theta_deg):
    """偏轴模量 E_x(θ)，单位 GPa。"""
    compliance = np.linalg.inv(q_bar(theta_deg))
    return 1.0 / compliance[0, 0]


# ---------- 0~90° 全扫描 ----------
angles = np.arange(0, 91, 1.0)
ex_curve = np.array([ex_offaxis(a) for a in angles])

# 关键角度细看 + 拉剪耦合项（ηxy = -Q̄16/Q̄11 的量级感）
key_rows = []
for a in (0, 10, 20, 30, 45, 60, 75, 90):
    qb = q_bar(a)
    exv = ex_offaxis(a)
    # 偏轴剪切耦合项 Q̄16（正交各向异性单层板偏轴时非零！）
    th = np.radians(a)
    m, n = np.cos(th), np.sin(th)
    Q11, Q22, Q12, Q66 = Q[0, 0], Q[1, 1], Q[0, 1], Q[2, 2]
    q16 = (Q11 - Q12 - 2 * Q66) * m**3 * n - (Q22 - Q12 - 2 * Q66) * m * n**3
    key_rows.append({
        "偏轴角θ(°)": a,
        "偏轴模量Ex(GPa)": round(exv, 2),
        "相对0°保持率(%)": round(exv / E1 * 100, 1),
        "拉剪耦合项Q16(GPa)": round(q16, 2),
    })
df_key = pd.DataFrame(key_rows)
df_key.to_csv(os.path.join(OUT, "offaxis.csv"), index=False, encoding="utf-8-sig")

# ---------- 可视化 ----------
fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
ax.plot(angles, ex_curve, color="#1A5276", lw=2.5,
        label="偏轴模量 $E_x(\\theta)$")
ax.scatter([0, 45, 90], [E1, ex_offaxis(45), E2], color="#C0392B",
           zorder=5, s=45)
ax.annotate(f"0°：{E1:g} GPa\n（纤维方向，全额性能）", xy=(0, E1),
            xytext=(6, 165), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1))
ax.annotate(f"45°：{ex_offaxis(45):.1f} GPa\n（掉到只剩 1/12）", xy=(45, ex_offaxis(45)),
            xytext=(48, 60), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1))
ax.annotate(f"90°：{E2:g} GPa\n（垂直纤维，树脂扛力）", xy=(90, E2),
            xytext=(66, 20), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1))
ax.axvspan(20, 70, color="#F39C12", alpha=0.10,
           label="性能塌陷区：单层板偏轴几乎不可用")
ax.set_xlabel("纤维方向与受力方向的夹角 θ（°）", fontsize=11)
ax.set_ylabel("偏轴拉伸模量 $E_x$（GPa）", fontsize=11)
ax.set_title("步骤2：偏轴性能扫描——转个角度，刚度从 181 掉到 10 GPa",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=9.5, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
for d in (OUT, PRINT):
    fig.savefig(os.path.join(d, "step2_偏轴性能曲线.png"))
plt.close(fig)

# ---------- 结论打印 ----------
print("=" * 62)
print("步骤2：偏轴扫描完成 → output/offaxis.csv")
print("=" * 62)
print(df_key.to_string(index=False))
print("-" * 62)
print("三个关键观察：")
print(f"  ① 转到 30° 模量只剩 {ex_offaxis(30):.1f} GPa"
      f"（{ex_offaxis(30)/E1*100:.0f}%）——掉得比想象快得多")
print(f"  ② 45° 时拉剪耦合项 Q16 = {key_rows[4]['拉剪耦合项Q16(GPa)']:.1f} GPa（不为 0）"
      "：偏轴单层板受拉会\"斜着变形\"（拉剪耦合），")
print("     这就是为什么单层板不能单独用、必须对称铺层！")
print(f"  ③ 45° 模量虽然低（{ex_offaxis(45):.1f} GPa），但 ±45° 成对叠加后")
print("     剪切性能极强——下一步用 CLT 揭晓。")


# ---- Aliases for step3 import ----
Q_bar = q_bar
offaxis_props = ex_offaxis


# ---- Aliases for step3 import ----
Q_bar = q_bar
offaxis_props = ex_offaxis
