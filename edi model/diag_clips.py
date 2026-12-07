import numpy as np, pandas as pd, glob, os

files = sorted(glob.glob("how2sign_dataset_2k/sequences/*.npy"))[:30]
means, zero_frames, stds = [], 0, []
total_frames = 0

for f in files:
    x = np.load(f)                       # (T, 411)
    means.append(x.mean(axis=0))
    stds.append(x.std(axis=0))
    zero_frames += int((np.abs(x).sum(axis=1) == 0).sum())
    total_frames += len(x)

means = np.stack(means)                  # (30, 411)
print("Frames that are ALL zeros:", zero_frames, "of", total_frames)

# how different are clips from each other?
d = np.linalg.norm(means[:, None] - means[None], axis=-1)
print("Mean distance between clip averages:", d[np.triu_indices(len(d), 1)].mean())
print("Mean within-clip feature std       :", np.mean(stds))

# which features carry almost no variation?
all_std = np.stack(stds).mean(axis=0)
print("Features with std < 0.01:", int((all_std < 0.01).sum()), "of 411")

# group by landmark part (x, y, conf per landmark; check your ordering)
print("Avg std, body  (0-74)   :", all_std[0:75].mean())
print("Avg std, face  (75-284) :", all_std[75:285].mean())
print("Avg std, L hand(285-347):", all_std[285:348].mean())
print("Avg std, R hand(348-410):", all_std[348:411].mean())