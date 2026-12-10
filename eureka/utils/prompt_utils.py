"""Compose task-independent rules with the current task's reward inputs."""
from pathlib import Path


REWARD_INPUT_FILES = {
    "FrankaTableSetting": "table_setting_reward_signature.txt",
    "ShadowHandDoorCloseInward": "door_close_reward_signature.txt",
}


def build_system_prompt(prompt_dir, task):
    directory = Path(prompt_dir)
    # Shared rules are unconditional; adding a task can change only its inputs.
    sections = (
        ("Role", "initial_system.txt"),
        ("Shared TorchScript rules", "torchscript_rules.txt"),
        ("Shared output rules", "code_output_tip.txt"),
        ("Reward inputs for the current task", REWARD_INPUT_FILES.get(task, "reward_signature.txt")),
    )
    return "\n\n".join(
        heading + "\n" + (directory / filename).read_text().strip()
        for heading, filename in sections
    )
