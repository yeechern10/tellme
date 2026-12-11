import importlib
import pkgutil

import app


def test_every_app_module_imports():
    failures = {}
    for module in pkgutil.walk_packages(app.__path__, "app."):
        try:
            importlib.import_module(module.name)
        except Exception as exc:  # noqa: BLE001 - collect every failure for one readable report
            failures[module.name] = repr(exc)
    assert failures == {}
