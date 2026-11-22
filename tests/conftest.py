import os
import pytest


def pytest_collection_modifyitems(items):
    if not os.getenv("GIULIA_ROOT"):
        for item in items:
            if "giulia" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="GIULIA_ROOT is not set"))
