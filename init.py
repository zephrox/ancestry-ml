import numpy as np
import pandas as pd
import os

os.makedirs("data/raw", exist_ok=True)

# Fake settings
n_samples = 300          # 300 individuals
n_snps = 500             # 500 SNPs (features)

# Genotypes: 0,1,2 as integer encodings
X = np.random.randint(0, 3, size=(n_samples, n_snps))
sample_ids = [f"S{i}" for i in range(n_samples)]

df_X = pd.DataFrame(
    X,
    index=sample_ids,
    columns=[f"SNP_{j}" for j in range(n_snps)]
)
df_X.to_csv("data/raw/genotypes_raw.csv")

# Fake ancestry labels
ancestries = np.random.choice(["AFR", "EUR", "EAS", "SAS", "AMR"], size=n_samples)
df_y = pd.DataFrame({"sample_id": sample_ids, "ancestry": ancestries})
df_y.to_csv("data/raw/labels_raw.csv", index=False)

print("Dummy data created in data/raw/")
