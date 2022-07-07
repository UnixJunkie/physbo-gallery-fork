import seaborn as sns
from matplotlib import pyplot as plt


import pandas as pd


df = pd.DataFrame(data=[[1, 3], [1, 5], [2, 6], [2,9]], columns=['a', 'b'])


fig = plt.figure()
ax = sns.violinplot(x="a", y="b", data=df)

plt.show()
