"""The single versioned conversation renderer and assistant-only mask."""

from toy_slm.tokenizer import ByteTokenizer


_ALLOWED_ROLES = {"system", "user", "assistant"}


def validate_conversation(conversations: list[dict]) -> None:
    """Require an optional system turn followed by complete user/assistant pairs."""
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("conversations must be a non-empty list")
    for index, turn in enumerate(conversations):
        if not isinstance(turn, dict):
            raise ValueError(f"turn {index} must be an object")
        role = turn.get("role")
        content = turn.get("content")
        if not isinstance(role, str):
            raise ValueError(f"role at turn {index} must be a string")
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"unknown role at turn {index}: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"empty or non-string content at turn {index}")
        if role == "system":
            if index != 0:
                raise ValueError("system is allowed only as the first turn")
            continue
        expected = "user" if (index - (1 if conversations[0].get("role") == "system" else 0)) % 2 == 0 else "assistant"
        if role != expected:
            raise ValueError(f"turn {index} must have role {expected}")
    first_dialog_index = 1 if conversations[0].get("role") == "system" else 0
    dialog_turns = len(conversations) - first_dialog_index
    if dialog_turns < 2 or dialog_turns % 2 != 0:
        raise ValueError("conversation must contain complete user/assistant pairs")


class ChatTemplate:
    version = "toy-chat-v1"

    def encode(self, conversations: list[dict], tokenizer: ByteTokenizer) -> tuple[list[int], list[int]]:
        """Return full token IDs and next-token labels aligned to input positions."""
        validate_conversation(conversations)
        ids = [tokenizer.special_tokens.bos_id]
        supervised_positions: set[int] = set()
        for turn in conversations:
            ids.extend(tokenizer.encode(turn["role"] + "\n"))
            content_start = len(ids)
            content_ids = tokenizer.encode(turn["content"])
            ids.extend(content_ids)
            if turn["role"] == "assistant":
                supervised_positions.update(range(content_start, content_start + len(content_ids)))
            ids.extend(tokenizer.encode("\n"))
        ids.append(tokenizer.special_tokens.eos_id)
        supervised_positions.add(len(ids) - 1)
        labels = [
            ids[index + 1] if index + 1 in supervised_positions else -100
            for index in range(len(ids) - 1)
        ]
        labels.append(-100)
        return ids, labels
