import numpy as np
import matplotlib.pyplot as plt

path = "/ssdg/spl_yejin/workspace/open_rod/data/libero/trajectories/rodri_libero_goal_swap_seed7_20261026T001015_334768Z/rodri/libero_goal_swap/task_00/ep_0000.npz"

with np.load(path) as data:
    eef = data["eef_pos"]
    joints = data["joint_pos"]

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

ax.plot(eef[:, 0], eef[:, 1], eef[:, 2], label="RodriNet")
ax.scatter(*eef[0], marker="o", label="Start")
ax.scatter(*eef[-1], marker="x", label="End")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("RodriNet EEF Trajectory")
ax.legend()
plt.tight_layout()
plt.savefig("rodri_eef_trajectory.png", dpi=200)
plt.show()