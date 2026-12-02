import json
from pathlib import Path

from conftest import FakeClient, world
from vsss_ai.env import ResetScenario, VSSSNavigationEnv


def test_evaluation_scenarios_are_fixed_and_geometrically_valid():
    path = Path(__file__).resolve().parents[1] / "configs" / "evaluation_scenarios_v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    scenarios = document["scenarios"]
    assert len(scenarios) == 30
    assert sum(item["category"] == "clear" for item in scenarios) == 10
    assert sum(item["category"] == "three_obstacles" for item in scenarios) == 20
    env = VSSSNavigationEnv(client=FakeClient())
    frame = world()
    for item in scenarios:
        scenario = ResetScenario.from_mapping(item, env.config)
        env._validate_scenario_geometry(scenario, frame)
    env.close()

