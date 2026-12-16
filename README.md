# balancia_mujoco

Two-wheeled self-balancing robot trained with PPO (Stable-Baselines3) in MuJoCo, with interactive RL and PID viewers.

![Balancia MuJoCo demo](media/demo.gif)

## Project Structure

| Path | Purpose |
| --- | --- |
| `assets/` | MuJoCo robot model (`two_wheeled.xml`) and studio scene (`scene_studio.xml`) |
| `cad/` | FreeCAD model, STEP, STL parts, and 3D-printing instructions |
| `src/balancia_mujoco/envs/` | Gymnasium environment (`TwoWheeledBalance-v0`) and studio scene helper |
| `scripts/` | Training, RL/PID/model viewers, and checkpoint cleanup utilities |
| `tests/` | Environment and scene tests |

## Setup

Python 3.11+ is required:

```bash
git clone https://github.com/AbdelbakiJeddi/balancia_robot.git
cd balancia_robot
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # editable install required so paths resolve assets/
```

## Train

```bash
python scripts/train_rl.py --timesteps 1000000 --n-envs 8
python scripts/train_rl.py --no-randomize-commands --timesteps 500000
python scripts/train_rl.py --resume --enable-pushes --randomize-domain --timesteps 1000000

python scripts/watch_training.py    # watch latest checkpoint while training
tensorboard --logdir logs
```

Checkpoints are saved under `trained_models/`. Prune intermediate checkpoints with:

```bash
python scripts/clean_checkpoints.py --dry-run --keep-last 3
python scripts/clean_checkpoints.py --keep-last 3
```

## Play

```bash
python scripts/play_rl.py                  # RL policy + arrow-key drive/turn
python scripts/play_rl.py --studio         # studio lighting and checker floor
python scripts/play_rl.py --balance-only   # pure balance policy, no drive/turn wrappers
python scripts/play_pid.py                 # classical PID baseline
python scripts/view_model.py --studio      # raw model viewer (no controller)
```

Controls in `play_rl.py`:
- `UP` / `DOWN`: forward/backward target speed
- `LEFT` / `RIGHT`: turn left/right
- `ENTER`: zero speed and turn targets
- `SPACE` / `P`: apply a push impulse
- `R`: reset robot

## Dev

```bash
pytest          # use PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest if ROS 2 is sourced
ruff check
```

## License

MIT — see [LICENSE](LICENSE).
