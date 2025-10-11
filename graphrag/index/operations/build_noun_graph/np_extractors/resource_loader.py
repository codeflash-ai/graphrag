# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Util functions needed for nltk-based noun-phrase extractors (i.e. TextBlob)."""

from functools import lru_cache

import nltk


@lru_cache(maxsize=64)
def download_if_not_exists(resource_name) -> bool:
    """Download nltk resources if they haven't been already."""
    # Precompute all category/resource_name paths for efficiency
    root_categories = (
        "corpora",
        "tokenizers",
        "taggers",
        "chunkers",
        "classifiers",
        "stemmers",
        "stopwords",
        "languages",
        "frequent",
        "gate",
        "models",
        "mt",
        "sentiment",
        "similarity",
    )
    resource_paths = [f"{category}/{resource_name}" for category in root_categories]
    for path in resource_paths:
        try:
            nltk.find(path)
            return True  # noqa: TRY300
        except LookupError:
            continue

    # is not found, download
    nltk.download(resource_name)
    return False
