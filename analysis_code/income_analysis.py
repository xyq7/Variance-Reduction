import json
incomes = []
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
csv_file_path = './data/income/filtered_default.csv'
csv_data = pd.read_csv(csv_file_path)

csv_incomes = np.log1p(csv_data['TOTAL INCOME FROM WAGES AND SALARY IN PAST CALENDAR YEAR (TRUNC) (2004)'].tolist())


cnt = 0
with open('./data/income/regression_level1.json', 'r') as file:
    # 逐行读取
    for line in file:
        # 解析每一行的JSON数据
        item = json.loads(line)
        # 打印income字段
        if 'income' in item:
            incomes.append(item['income'])
        cnt += 1
print(cnt)
incomes = np.log1p(np.array(incomes))
mae = np.mean(np.abs(incomes - np.array(csv_incomes)))
print(f"MSE: {mae}")

mean_income = np.mean(incomes)
std_income = np.std(incomes)
print(f"Mean Income: {mean_income}")
print(f"Standard Deviation of Income: {std_income}")

data_level2 = []
with open('./data/income/regression_level2.json', 'r') as file:
    for line in file:
        item = json.loads(line)
        if 'income' in item:
            data_level2.append(item['income'])
data_level2 = np.log1p(np.array(data_level2))

data_level3 = []
with open('./data/income/regression_level3.json', 'r') as file:
    for line in file:
        item = json.loads(line)
        if 'income' in item:
            data_level3.append(item['income'])
data_level3 = np.log1p(np.array(data_level3))
plt.figure(figsize=(6, 4))
data = [csv_incomes,
    incomes,
     data_level2,
     data_level3
]

color_palette = sns.color_palette("turbo", len(data))
ax = sns.violinplot(data=data,
    palette=color_palette,
    inner=None,
    scale="width",
    linewidth=0,
    saturation=0.4,
)
sns.boxplot(
    data=data,
    palette=color_palette,
    width=0.2,
    flierprops={"marker": "x"},
    boxprops={"zorder": 2, "linewidth": 1},
    whiskerprops={"linewidth": 1, "linestyle": "dotted"},
    medianprops={"linestyle": "--", "linewidth": 1},
    ax=ax,
)
names_fig2 = [
    "Real Data",
    "Level 1",
    "Level 2",
    "Level 3"
]
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
handles, labels = [], []
boxes = [
    plt.Rectangle(
        (0, 0), 1, 1, fc=color_palette[i], label="Box", zorder=2, edgecolor="black"
    )
    for i in range(len(data))
]
centerline = plt.Line2D([0], [0], color="black", linestyle="--", label="Centerline")
limits = plt.Line2D([0], [0], color="black", linestyle="-", label="Limits")
whiskers = plt.Line2D([0], [0], color="black", linestyle="dotted", label="Whiskers")
points = plt.Line2D(
    [0], [0], marker="x", markersize=5, color="black", linestyle="", label="Points"
)

handles.extend(boxes + [centerline, limits, whiskers, points])
plt.xticks(range(len(data)), names_fig2, fontsize=14)
plt.yticks(fontsize=14)

plt.ylabel('Log Income', fontsize=16)
plt.tight_layout()
plt.savefig("income.png", dpi=300, bbox_inches="tight")
plt.savefig("income.pdf", dpi=300, bbox_inches="tight")
