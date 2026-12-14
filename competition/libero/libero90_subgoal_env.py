"""LIBERO-90 with the goal's progress in every result, for attempt (collection) rounds only, never an eval.

Libero90Env plus `atoms`: each predicate of the task's BDDL goal ("In butter_2 wooden_cabinet_1_top_region") mapped
to whether it holds, read with LIBERO's own _eval_predicate, and two milestones on the goal's first movable object:
"grasped" (robosuite's gripper-contact grasp check) and "lifted" (LIFT_M above its height at reset). A task whose
goal names no movable object (a drawer) has no milestones. The final state's atoms are read before the scene closes.
"""

from libero90_env import Libero90Env

LIFT_M = 0.03


class Libero90SubgoalEnv(Libero90Env):
    _z0: float | None = None  # the target object's height at reset
    _final: dict | None = None  # the atoms of the state the episode ended in, read before its scene closed

    def rollout(self, history, action):
        if not len(history):
            self._z0 = None
        self._final = None
        result = super().rollout(history, action)
        result["atoms"] = self._atoms() if self.scene is not None else self._final
        return result

    def _drop(self) -> None:
        if self.scene is not None:
            self._final = self._atoms()
        super()._drop()

    def _atoms(self) -> dict[str, bool]:
        env = self.scene.env
        atoms = {" ".join(a): bool(env._eval_predicate(a)) for a in env.parsed_problem["goal_state"]}
        target = next((n for a in env.parsed_problem["goal_state"] for n in a[1:] if n in env.objects_dict), None)
        if target is not None:
            z = float(env.sim.data.body_xpos[env.obj_body_id[target]][2])
            if self._z0 is None:
                self._z0 = z
            gripper = env.robots[0].gripper
            atoms["grasped"] = bool(env._check_grasp(gripper=gripper, object_geoms=env.objects_dict[target]))
            atoms["lifted"] = z > self._z0 + LIFT_M
        return atoms
