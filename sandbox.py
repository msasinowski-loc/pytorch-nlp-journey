import numpy as np
lengths = np.array([10, 14, 18])
print(np.var(lengths))
print(np.std(lengths))
print((18 - lengths.mean()) / lengths.std())