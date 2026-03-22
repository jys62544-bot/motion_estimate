# 训练完后简单分析一下
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("logs/run_20260102_025843_joints.csv")
# 画出最后一个 Epoch 各部位的误差
last_epoch = df.iloc[-1, 1:] 
plt.figure(figsize=(12, 6))
last_epoch.plot(kind='bar')
plt.title("Per Joint MPJPE (Final Epoch)")
plt.ylabel("Error (mm)")
plt.show()