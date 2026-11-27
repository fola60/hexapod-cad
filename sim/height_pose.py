"""Standing joint pose for a commanded body height.

With a height command, the policy's actions are offsets around stand_pose(height) instead of around the fixed
default pose, so the +/- action_scale range covers a useful band of heights. At the nominal height the pose is the
model's default keyframe, so behaviour there is unchanged.

Each leg is treated as the planar femur/tibia chain of the model: the foot keeps its horizontal reach and moves
down by (height - nominal) relative to the body. Hips stay at their default angle.
"""
import mujoco
import numpy as np


class HeightPose:
    def __init__(self, model, joint_ids, default_q, nominal_height, n=81, span=0.06):
        m = model
        names = [m.joint(int(j)).name for j in joint_ids]
        self.default_q = np.asarray(default_q, dtype=np.float64)
        self.nominal = float(nominal_height)
        nu = len(names)
        self.lo = m.jnt_range[joint_ids, 0].copy()
        self.hi = m.jnt_range[joint_ids, 1].copy()

        # link lengths from the model: femur axis -> knee axis, knee axis -> foot centre (per leg)
        legs = {}
        for i, n_ in enumerate(names):
            leg, part = n_.rsplit("_", 1)
            legs.setdefault(leg, {})[part] = i
        self.legs = []
        for leg, idx in legs.items():
            tib_body = m.jnt_bodyid[joint_ids[idx["tibia"]]]
            foot = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tib_body and m.geom(g).name.endswith("foot")]
            L1 = float(np.linalg.norm(m.body_pos[tib_body]))
            L2 = float(np.linalg.norm(m.geom_pos[foot[0]])) if foot else 0.0
            self.legs.append((idx["femur"], idx["tibia"], L1, L2))

        self.heights = np.linspace(self.nominal - span, self.nominal + span, n)
        self.table = np.zeros((n, nu))
        self.valid = np.zeros(n, dtype=bool)
        for k, h in enumerate(self.heights):
            q, ok = self._solve(h - self.nominal)
            self.table[k], self.valid[k] = q, ok

    def _solve(self, dh):
        q = self.default_q.copy()
        ok = True
        for fi, ti, L1, L2 in self.legs:
            r, z = L1, -(L2 + dh)                       # foot target in the femur-axis frame (x out, z up)
            d = np.hypot(r, z)
            if d > L1 + L2 - 1e-6 or d < abs(L1 - L2) + 1e-6:
                ok = False
                d = np.clip(d, abs(L1 - L2) + 1e-6, L1 + L2 - 1e-6)
            alpha = np.arctan2(z, r)
            beta = np.arccos(np.clip((L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d), -1, 1))
            gamma = np.arccos(np.clip((L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2), -1, 1))
            q[fi] = self.default_q[fi] + alpha + beta     # femur: + lifts the knee (0 = level)
            q[ti] = self.default_q[ti] + gamma - np.pi / 2  # tibia: + swings the foot out (0 = vertical)
        if np.any(q < self.lo) or np.any(q > self.hi):
            ok = False
        return np.clip(q, self.lo, self.hi), ok

    def range(self):
        """Lowest and highest height whose pose is inside the joint limits."""
        h = self.heights[self.valid]
        return float(h.min()), float(h.max())

    def pose(self, height):
        """Stand pose (radians, actuator order) for a body height in metres; linear interpolation of the table."""
        return np.array([np.interp(height, self.heights, self.table[:, j]) for j in range(self.table.shape[1])])


def nominal_height(model, key_id, base_body, floor_geom):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, key_id)
    mujoco.mj_forward(model, d)
    return float(d.xpos[model.body(base_body).id][2] - d.geom_xpos[model.geom(floor_geom).id][2])
