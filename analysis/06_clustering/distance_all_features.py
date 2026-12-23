import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

corrected_presence_matrix_np = np.load("corrected_presence_matrix.npy")
corrected_presence_matrix = pd.DataFrame(corrected_presence_matrix_np)


raw_distance = pd.DataFrame(
	squareform(
		pdist(corrected_presence_matrix, metric="euclidean")
	),
	index = corrected_presence_matrix.index,
	columns = corrected_presence_matrix.index
)


print(raw_distance.head())
np.save("eu_dist_all_corrected_features.npy", raw_distance.to_numpy())

print("distance has been calculated for all corrected features")

