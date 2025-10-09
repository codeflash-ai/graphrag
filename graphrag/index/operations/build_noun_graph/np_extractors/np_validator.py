# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Util functions to tag noun phrases for filtering."""


def is_compound(tokens: list[str]) -> bool:
    """List of tokens forms a compound noun phrase."""
    for token in tokens:
        if "-" in token:
            stripped = token.strip()
            if (
                len(stripped) > 1
                and "-" in stripped
                and len(stripped.split("-", 1)) > 1
            ):
                return True
    return False


def has_valid_token_length(tokens: list[str], max_length: int) -> bool:
    """Check if all tokens have valid length."""
    return all(len(token) <= max_length for token in tokens)


def is_valid_entity(entity: tuple[str, str], tokens: list[str]) -> bool:
    """Check if the entity is valid."""
    tag = entity[1]
    if tag not in ("CARDINAL", "ORDINAL"):
        return len(tokens) > 0
    return len(tokens) > 1 or is_compound(tokens)
