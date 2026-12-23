import os
import glob
import pandas as pd
import numpy as np

input_dir = "."
# output_dir = "top25" 
output_dir = "top250" 
os.makedirs(output_dir, exist_ok=True)

csv_files = glob.glob(os.path.join(input_dir, "*_biomarkers.csv"))

for file in csv_files:
    df = pd.read_csv(file)

    # Add segment length
    # df["Length"] = df["end"] - df["start"] + 1
    df["_random"] = np.random.random(len(df))

    # Sort by all four criteria
    df = df.sort_values(
        by=[
            "Target prevalence",
            "Background prevalence",
            "Maximum other-group prevalence",
            "_random"
        ],
        ascending=[False, True, True, True]
    )

    # Select the top n
    # top_df = df.head(25)
    top_df = df.head(250)

    output_path = os.path.join(
        output_dir,
        os.path.basename(file)
    )

    top_df.to_csv(output_path, index=False)

    print(f"{os.path.basename(file)}: saved {len(top_df)} rows")

print(f"\nFinished. Top 100 biomarker files saved in '{output_dir}/'.")
