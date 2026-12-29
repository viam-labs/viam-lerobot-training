"""Task paraphrases for policies that read a plain `task` string (pi05 and the like).

LeRobot only rotates `task_aug` rows for policies that render the language columns. For the others
`item["task"]` is swapped as samples load, with the same rotation.
"""

import hashlib
import json
import os

ENV = "VIAM_PARAPHRASES"  # path to a JSON file: {task: [task, *paraphrases]}


def pick(words: list[str], index: int) -> str:
    """The wording for frame `index`, as language_render._resolve_task picks it."""
    digest = hashlib.blake2b(f"task_aug:{index}".encode(), digest_size=8).digest()
    return words[int.from_bytes(digest, "big") % len(words)]


def swap(item: dict, words: dict[str, list[str]]) -> dict:
    item["task"] = pick(words[item["task"]], int(item["index"]))
    return item


def install() -> None:
    """Wrap LeRobotDataset's item access when the env var is set."""
    path = os.environ.get(ENV)
    if not path:
        return
    with open(path) as f:
        words = json.load(f)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    get, get_many = LeRobotDataset.__getitem__, LeRobotDataset.__getitems__

    def __getitem__(self, idx):
        item = get(self, idx)
        # A slice comes back as a list whose items already came through here one by one.
        return swap(item, words) if isinstance(item, dict) else item

    # Torch's batched loading calls this instead of __getitem__.
    def __getitems__(self, indices):
        return [swap(item, words) for item in get_many(self, indices)]

    LeRobotDataset.__getitem__ = __getitem__
    LeRobotDataset.__getitems__ = __getitems__
