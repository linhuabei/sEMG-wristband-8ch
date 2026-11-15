"""加载用户自己写的 .py 算法，文件里要有 NAME、TYPE 和 predict(ctx)。"""
import importlib.util
import os
import uuid


class AlgorithmError(Exception):
    pass


def default_algorithms_dir():
    from core.paths import resource_dir
    return resource_dir("examples")


def list_builtin_algorithms():
    folder = default_algorithms_dir()
    out = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".py") and name != "__init__.py":
                out.append(os.path.join(folder, name))
    return out


def load_algorithm(path):
    path = os.path.abspath(path)
    if not os.path.isfile(path) or not path.endswith(".py"):
        raise AlgorithmError("请选择 .py 算法文件")

    spec = importlib.util.spec_from_file_location(
        "user_algorithm_" + uuid.uuid4().hex[:8], path)
    if spec is None or spec.loader is None:
        raise AlgorithmError("无法加载该 .py 文件")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # NAME 不写就用文件名顶上
    name = getattr(mod, "NAME", None)
    if not name:
        name = os.path.splitext(os.path.basename(path))[0]

    algo_type = getattr(mod, "TYPE", "gesture")
    if algo_type not in ("gesture", "angles"):
        raise AlgorithmError("TYPE 字段必须为 gesture 或 angles")

    predict = getattr(mod, "predict", None)
    if not callable(predict):
        raise AlgorithmError("算法中未找到 predict(ctx) 函数")

    return {
        "path": path,
        "name": str(name),
        "type": algo_type,
        "module": mod,
    }
