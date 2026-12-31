"""The planner of controllers/x2 on the simulator's exact state, without the estimator. For telling planner faults from estimator faults."""
import importlib.util
from pathlib import Path
from time import thread_time

import numpy as np

_spec = importlib.util.spec_from_file_location("x2_controller", Path(__file__).resolve().parents[1] / "x2" / "controller.py")
_x2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_x2)


class Controller(_x2.Controller):
    SENSORS = False

    def act(self, obs, preview):
        deadline = thread_time() + self.budget
        if self.ref is not None:
            preview = self.clock(obs.qpos[:3])
        d = self.d
        d.qpos[:], d.qvel[:], d.ctrl[:] = obs.qpos, obs.qvel, obs.ctrl
        d.qacc_warmstart[:] = obs.qacc_warmstart
        sent = np.ascontiguousarray(obs.issued, dtype=float)
        arrays = [self.work, self.out, self.launch, sent, preview.qpos, preview.qvel, preview.pos, preview.quat, preview.lin]
        arrays = [np.ascontiguousarray(x, dtype=float) if x is not self.work else x for x in arrays]
        phase = self.run(self.m._address, self.nominal._address, d._address, *(x.ctypes.data for x in arrays),
                         int(obs.lag), len(sent), min(len(preview), 51), deadline)
        return self.out.copy()
