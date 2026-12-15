"""Print the portable JSON Schema to stdout."""
import json

from src.schemas.trajectory import Trajectory


if __name__ == '__main__':
    print(json.dumps(Trajectory.model_json_schema(), ensure_ascii=False, indent=2))
