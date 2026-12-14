"""LIBERO-Pro on FlashRobo's persistent scene: persist_scene.py keeps an episode's MuJoCo scene open between calls
instead of PEAR's re-open and replay of the whole history, and leaves each family to name its own controller. This
names LIBERO-Pro's, as FlashRobo's persist_libero_env.py names LIBERO's. Import it with FlashRobo's env directory and
this one on PYTHONPATH.
"""

from pear.envs.libero_pro.controller import MotionController
from pear.envs.libero_pro.env import LiberoProEnv
from persist_scene import PersistentSceneMixin


class PersistentLiberoProEnv(PersistentSceneMixin, LiberoProEnv):
    _CONTROLLER = MotionController
