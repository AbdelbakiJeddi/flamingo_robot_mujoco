"""
Studio presentation look for the robot (floor + background only).

assets/scene_studio.xml includes the unchanged two_wheeled.xml and adds a
skybox, floor texture, lights and cameras. The robot file already owns the
"ground" plane, so instead of adding a second floor we re-skin its material
here after loading. Physics (contacts, masses, robot geometry) is untouched.
"""

from pathlib import Path

import mujoco

STUDIO_SCENE_PATH = str(
    Path(__file__).resolve().parents[1] / "assets" / "scene_studio.xml"
)


def apply_studio_look(model):
    """Re-skin the ground with the studio checker texture and enlarge it visually."""
    mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "ground_material")
    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "floor_tex")
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    if min(mat_id, tex_id, geom_id) < 0:
        return  # not the studio scene; leave model as-is

    model.mat_texid[mat_id, mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_id
    model.mat_texrepeat[mat_id] = [5.0, 5.0]   # texuniform: 5 textures/m -> 10 cm squares
    model.mat_texuniform[mat_id] = 1
    model.mat_rgba[mat_id] = [1.0, 1.0, 1.0, 1.0]
    model.mat_reflectance[mat_id] = 0.08
    model.mat_specular[mat_id] = 0.15
    model.mat_shininess[mat_id] = 0.1

    # Plane collision is infinite; size only affects rendering.
    model.geom_size[geom_id, :2] = [6.0, 6.0]
    model.geom_rgba[geom_id] = [1.0, 1.0, 1.0, 1.0]

    # Dim the robot file's own top light so the studio key light dominates.
    light_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "top_light")
    if light_id >= 0:
        model.light_diffuse[light_id] = [0.25, 0.25, 0.25]
