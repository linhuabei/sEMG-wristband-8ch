# -*- coding: utf-8 -*-
<<<<<<< HEAD
"""英文文件名的兼容入口，实现放在 连续关节角_CNNTransformer.py。"""
=======
>>>>>>> 6809a3ec6d59a250691456d98fb7ad698656ee4f
import importlib.util as _ilu
from pathlib import Path as _Path

_中文插件 = _Path(__file__).resolve().with_name("连续关节角_CNNTransformer.py")
_spec = _ilu.spec_from_file_location("连续关节角_CNNTransformer", str(_中文插件))
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

NAME = _mod.NAME
TYPE = _mod.TYPE
predict = _mod.predict
reset = getattr(_mod, "reset", None)
