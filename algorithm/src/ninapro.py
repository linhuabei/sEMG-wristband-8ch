# -*- coding: utf-8 -*-
"""读 NinaPro DB2，顺手做一份 npz 缓存。

数据在 算法/公开数据集/Ninapro/DB2/，每人一个 DB2_sN.zip，里面是 S1_E1_A1.mat 之类。
zip 能直接流式读，不用先解压。

用到的变量：emg (T,12)、glove (T,22)、stimulus/restimulus (T,1)、
repetition/rerepetition (T,1)。滤波和滑窗不在这，在 preprocess.py 和 dataset.py。
"""
import os
import time
import zipfile

import numpy as np
import scipy.io as sio

from config import DB2_DIR

VARS = ["emg", "glove", "stimulus", "restimulus", "repetition", "rerepetition"]


def _open_member(subject, exercise):
    """优先从 zip 里拿，没有再看解压好的文件。"""
    zip_path = DB2_DIR / f"DB2_s{subject}.zip"
    if zip_path.exists():
        zf = zipfile.ZipFile(zip_path)
        names = [n for n in zf.namelist()
                 if n.endswith(f"S{subject}_E{exercise}_A1.mat")]
        if names:
            return zf.open(names[0]), f"{zip_path.name}!{names[0]}", zf
        zf.close()
    direct = DB2_DIR / f"S{subject}_E{exercise}_A1.mat"
    if direct.exists():
        return str(direct), direct.name, None
    raise FileNotFoundError(
        f"找不到 DB2 受试者 {subject} 练习 {exercise} 的数据：{zip_path} / {direct}")


def read_subject_mat(subject, exercise):
    """只把 VARS 里那几个变量捞出来，别整份 loadmat 进来。"""
    fh, desc, zf = _open_member(subject, exercise)
    try:
        md = sio.loadmat(fh, variable_names=VARS)
    finally:
        if hasattr(fh, "close"):
            fh.close()
        if zf is not None:
            zf.close()
    out = {}
    for k in VARS:
        if k in md:
            out[k] = np.asarray(md[k])
    out["_source"] = desc
    return out


def build_cache(subject, exercise, data_cfg, force=False, verbose=True):
    """抽想要的通道存成小 npz。emg 只留 1-8 路（约 58 MB/人），glove 全留，回归要用。"""
    path = data_cfg.cache_path(subject)
    if path.exists() and not force:
        return path
    t0 = time.time()
    md = read_subject_mat(subject, exercise)
    emg = np.ascontiguousarray(md["emg"][:, data_cfg.emg_slice], dtype=np.float32)
    payload = {
        "emg": emg,
        "stimulus": np.asarray(md.get("stimulus", np.zeros((emg.shape[0], 1))),
                               dtype=np.int8).ravel(),
        "restimulus": np.asarray(md.get("restimulus", np.zeros((emg.shape[0], 1))),
                                 dtype=np.int8).ravel(),
        "repetition": np.asarray(md.get("repetition", np.zeros((emg.shape[0], 1))),
                                 dtype=np.int8).ravel(),
        "rerepetition": np.asarray(md.get("rerepetition", np.zeros((emg.shape[0], 1))),
                                   dtype=np.int8).ravel(),
        "subject": np.int16(subject),
        "exercise": np.int8(exercise),
    }
    if "glove" in md:
        payload["glove"] = np.asarray(md["glove"], dtype=np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    if verbose:
        print(f"  [cache] S{subject} E{exercise}: {emg.shape[0]} 点 "
              f"({emg.shape[0] / 2000:.0f} s) -> {path.name}  {time.time() - t0:.1f}s")
    return path


def load_subject(subject, exercise, data_cfg):
    """读缓存，没有就先建。"""
    path = data_cfg.cache_path(subject)
    if not path.exists():
        build_cache(subject, exercise, data_cfg, verbose=False)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def ensure_cache(data_cfg, verbose=True, force=False):
    """把所有受试者过一遍，返回成功的那批。"""
    ok, bad = [], []
    for s in data_cfg.subject_list:
        try:
            build_cache(s, data_cfg.exercise, data_cfg, force=force, verbose=verbose)
            ok.append(s)
        except Exception as exc:
            bad.append((s, str(exc)))
            if verbose:
                print(f"  [cache] S{s} 读取失败：{exc}")
    if bad and verbose:
        print(f"  [cache] 共 {len(bad)} 位受试者读取失败：{[b[0] for b in bad]}")
    return ok


def cache_size_mb(data_cfg):
    total = 0
    for s in data_cfg.subject_list:
        p = data_cfg.cache_path(s)
        if p.exists():
            total += os.path.getsize(p)
    return total / 1024 ** 2
