#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
check_video_loading.py
======================
复刻 ms-swift / Qwen2.5-Omni 训练时的"视频 + 音频"加载链路, 对所有数据集
样本逐个跑一遍 (不进行任何训练 / 前向), 用子进程硬超时定位会导致训练卡死的
坏视频。

加载链严格复刻自:
  ms-swift/swift/llm/template/template/qwen.py:616-660  (Qwen2_5OmniTemplate.replace_tag)
      _video = fetch_video({'video': path})           # qwen_omni_utils -> 解码视频帧
      if isinstance(_video, Tensor): _video.to(uint8)  # 强制 materialize
      if use_audio_in_video:
          librosa.load(path, sr=sampling_rate)[0]      # 从视频里抽音频
  ms-swift/swift/llm/model/model/qwen.py:713          (patch_qwen_vl_utils)
      把 MAX_PIXELS / FPS_MAX_FRAMES / FPS_MIN_FRAMES 等环境变量注入
      qwen_omni_utils.vision_process, 让 fetch_video 用和训练一样的分辨率/帧数

为什么要用"子进程硬超时", 而不是 signal.alarm:
  fetch_video 底层走 decord / torchvision / ffmpeg 的 C 扩展, Python 层的
  SIGALRM 在 native 死锁时根本不会被处理。只有 kill 掉整个子进程才能可靠中断。
  因此采用 "常驻 worker 进程池 + 父进程看门狗" 架构: 某条 video 处理时间超过
  --timeout 仍未返回, 父进程就 kill 掉那个 worker, 把这条 video 记为 HANG,
  再起一个干净的 worker 继续跑剩下的。一条坏视频只会拖死它自己那个 worker。

用法 (在训练所用的同一套环境 / 同一台机器上跑):
  python train/util/check_video_loading.py                       # 全量, 默认数据集
  python train/util/check_video_loading.py --limit 50            # 每个数据集只抽 50 条快速冒烟
  python train/util/check_video_loading.py --datasets MELD MIntRec2.0 # 只查指定数据集
  python train/util/check_video_loading.py --timeout 90 --num-workers 8

环境变量 (不传则用 Train_OPSD_step2_7B_cold_200.sh 的默认值, 可被外部 export 覆盖):
  MAX_PIXELS=100352  FPS_MAX_FRAMES=16  FPS_MIN_FRAMES=4
  USE_AUDIO_IN_VIDEO=True  ENABLE_AUDIO_OUTPUT=0
"""

import os
import sys
import time
import queue as pyqueue
import argparse
import warnings
import importlib.util
import multiprocessing as mp
from datetime import datetime


def _silence_noisy_warnings():
    """与训练/eval 一致, 屏蔽 torchvision/librosa 的 deprecation 噪声 (无害)。"""
    warnings.filterwarnings(
        'ignore',
        message=r'The video decoding and encoding capabilities of torchvision are deprecated.*',
        category=UserWarning)
    warnings.filterwarnings(
        'ignore',
        message=r'PySoundFile failed. Trying audioread instead.*',
        category=UserWarning)
    warnings.filterwarnings(
        'ignore',
        message=r'librosa\.core\.audio\.__audioread_load.*',
        category=FutureWarning)


_silence_noisy_warnings()

# ---- train/ 目录定位 (本文件: train/util/check_video_loading.py) -------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.dirname(THIS_DIR)

# 训练与 eval 的视频/音频加载参数不同, 必须按 --source 选用, 否则体检不忠实
# (同一视频在 16 帧 vs 4 帧下解码耗时差很多)。外部已 export 的值优先,
# 与脚本里 ${VAR:-default} 语义一致 (见下方 apply_env_profile)。
#   训练: Train_OPSD_step2_7B_cold_200.sh:17-20
#   eval: run_eval_multi_gpu.sh:40-43 (1~4 帧, 更高单帧分辨率)
TRAIN_ENV_DEFAULTS = {
    'MAX_PIXELS': '100352',
    'FPS_MAX_FRAMES': '16',
    'FPS_MIN_FRAMES': '4',
    'USE_AUDIO_IN_VIDEO': 'True',
    'ENABLE_AUDIO_OUTPUT': '0',
}
EVAL_ENV_DEFAULTS = {
    'MAX_PIXELS': '200704',
    'FPS_MAX_FRAMES': '4',
    'FPS_MIN_FRAMES': '1',
    'USE_AUDIO_IN_VIDEO': 'True',
    'ENABLE_AUDIO_OUTPUT': '0',
}
ENV_KEYS = list(TRAIN_ENV_DEFAULTS.keys())


def apply_env_profile(source):
    """按 source 套用对应的帧/像素 env (外部已 export 的优先)。"""
    profile = TRAIN_ENV_DEFAULTS if source == 'train' else EVAL_ENV_DEFAULTS
    for k, v in profile.items():
        os.environ.setdefault(k, v)
    return profile

DEFAULT_DATASETS = [
    'MELD', 'MIntRec2.0', 'IEMOCAP',
]


def _truthy(s: str) -> bool:
    return str(s).strip().lower() in {'1', 'true', 'yes', 'y', 'on'}


# ============================================================================
# 子进程 worker: 常驻, 循环从 task_q 取 video, 跑加载链, 结果写 res_q
# ============================================================================
def _worker(wid, task_q, res_q, done_evt, env_snapshot, use_audio, sampling_rate):
    os.environ.update(env_snapshot)
    _silence_noisy_warnings()
    try:
        import torch
        from qwen_omni_utils import vision_process, fetch_video
        from swift.llm.model.model.qwen import patch_qwen_vl_utils
        # 与训练一致: 把 MAX_PIXELS/FPS_* 注入 vision_process (幂等, 有 _patch 卫语句)
        patch_qwen_vl_utils(vision_process)
        if use_audio:
            import librosa
    except Exception as e:  # worker 自身初始化失败 -> 致命, 上报后退出
        res_q.put(('fatal', wid, None, None, f'{type(e).__name__}: {e}'))
        return

    res_q.put(('ready', wid, None, None, None))
    while not done_evt.is_set():
        try:
            task = task_q.get(timeout=2)
        except pyqueue.Empty:
            continue
        dataset, path = task
        res_q.put(('start', wid, dataset, path, None))
        t0 = time.time()
        try:
            _v = fetch_video({'video': path})
            if isinstance(_v, torch.Tensor):
                _v = _v.to(torch.uint8)
            n_frames = int(_v.shape[0]) if hasattr(_v, 'shape') else -1
            if use_audio:
                _a = librosa.load(path, sr=sampling_rate)[0]
                _ = len(_a)
            del _v
            res_q.put(('ok', wid, dataset, path, f'{round(time.time() - t0, 2)}s/{n_frames}f'))
        except Exception as e:
            res_q.put(('error', wid, dataset, path, f'{type(e).__name__}: {e}'))


# ============================================================================
# 枚举: 复用训练 register 模块, load_dataset 拿到训练实际会遇到的 video 路径
# ============================================================================
def enumerate_videos(register_path, datasets, limit, num_proc, dedup):
    spec = importlib.util.spec_from_file_location('_ds_register', register_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['_ds_register'] = mod
    spec.loader.exec_module(mod)  # 触发所有 register_dataset()

    from swift.llm import load_dataset

    tasks = []          # [(dataset, path)]
    seen = set()
    per_ds_counts = {}
    for name in datasets:
        try:
            train_ds, _ = load_dataset(
                [name], split_dataset_ratio=0.0,
                num_proc=num_proc, load_from_cache_file=False, strict=False,
            )
        except Exception as e:
            print(f'[WARN] dataset {name} 加载失败, 跳过: {type(e).__name__}: {e}')
            per_ds_counts[name] = 'LOAD_FAILED'
            continue

        cnt = 0
        for s in train_ds:
            vids = s.get('videos') if isinstance(s, dict) else None
            if not vids:
                continue
            path = vids[0]
            if dedup:
                if path in seen:
                    continue
                seen.add(path)
            tasks.append((name, path))
            cnt += 1
            if limit and cnt >= limit:
                break
        per_ds_counts[name] = cnt
        print(f'[ENUM] {name:<16} -> {cnt} videos')

    return tasks, per_ds_counts


def enumerate_videos_eval(eval_cfg_path, datasets, limit, dedup):
    """复用 eval_dataset_multi_gpu.py 的 DATASET_CONFIGS / filter_fn /
    resolve_video_path, 枚举 test/val 切分的视频 (eval 实际会加载的那批)。"""
    import pandas as pd
    spec = importlib.util.spec_from_file_location('_eval_cfg', eval_cfg_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['_eval_cfg'] = mod
    spec.loader.exec_module(mod)

    CFG = mod.DATASET_CONFIGS
    resolve_video_path = mod.resolve_video_path
    base = mod.DATASET_BASE

    if not datasets:
        datasets = sorted(CFG.keys())

    tasks = []          # [(dataset, path)]
    seen = set()
    per_ds_counts = {}
    for name in datasets:
        if name not in CFG:
            print(f'[WARN] eval 配置里没有数据集 {name}, 跳过 (可选: {sorted(CFG.keys())})')
            per_ds_counts[name] = 'NO_CONFIG'
            continue
        c = CFG[name]
        csv_path = os.path.join(base, c['csv_relpath'])
        video_root = os.path.join(base, c['video_relroot'])
        try:
            df = pd.read_csv(csv_path)
            df = c['filter_fn'](df).reset_index(drop=True)
        except Exception as e:
            print(f'[WARN] dataset {name} CSV 读取失败, 跳过: {type(e).__name__}: {e}')
            per_ds_counts[name] = 'LOAD_FAILED'
            continue

        cnt = 0
        missing = 0
        for _, row in df.iterrows():
            path = resolve_video_path(video_root, row)
            if not path:           # eval 端遇到这种是 [WARN] 后 skip, 不会卡, 仅计数
                missing += 1
                continue
            if dedup:
                if path in seen:
                    continue
                seen.add(path)
            tasks.append((name, path))
            cnt += 1
            if limit and cnt >= limit:
                break
        per_ds_counts[name] = cnt
        tail = f' (另有 {missing} 条视频文件缺失, eval 会跳过)' if missing else ''
        print(f'[ENUM] {name:<16} -> {cnt} videos{tail}')

    return tasks, per_ds_counts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', choices=['train', 'eval'], default='train',
                    help="检查哪个切分: train=训练集(走训练 preprocessor, mode==train); "
                         "eval=测试/验证集(走 eval_dataset_multi_gpu.py 的 test/val filter)")
    ap.add_argument('--datasets', nargs='+', default=None,
                    help='要检查的数据集名 (不传: train 源=训练脚本那组; eval 源=eval 配置全部)')
    ap.add_argument('--register-path',
                    default=os.path.join(TRAIN_DIR, 'dataset', 'dataset_emo_omni_full_grpo.py'),
                    help='train 源的 dataset register 文件 (默认 GRPO 版, 与训练脚本一致)')
    ap.add_argument('--eval-config-path',
                    default=os.path.join(TRAIN_DIR, 'script_eval', 'eval_dataset_multi_gpu.py'),
                    help='eval 源的配置文件 (提供 DATASET_CONFIGS / filter_fn / resolve_video_path)')
    ap.add_argument('--timeout', type=float, default=120.0,
                    help='单条 video 加载超时秒数, 超过即判定为卡死 HANG (默认 120)')
    ap.add_argument('--num-workers', type=int,
                    default=min(16, max(2, (os.cpu_count() or 8) // 2)),
                    help='并发 worker 进程数')
    ap.add_argument('--num-proc', type=int, default=4,
                    help='load_dataset 枚举阶段的进程数')
    ap.add_argument('--limit', type=int, default=0,
                    help='每个数据集最多检查多少条 (0=全部, 用于快速冒烟)')
    ap.add_argument('--no-dedup', action='store_true',
                    help='不按路径去重 (默认去重, 同一个视频文件只查一次)')
    ap.add_argument('--sampling-rate', type=int,
                    default=int(os.getenv('SAMPLING_RATE', '16000')),
                    help='librosa 抽音频采样率 (Qwen2.5-Omni 默认 16000)')
    ap.add_argument('--report-dir',
                    default=os.path.join(THIS_DIR, 'video_check_report'),
                    help='报告输出目录')
    args = ap.parse_args()

    # 按 --source 套用对应的帧/像素 env, 必须在任何 env 读取/快照之前
    apply_env_profile(args.source)

    use_audio = _truthy(os.environ.get('USE_AUDIO_IN_VIDEO', 'True'))

    if args.datasets is None and args.source == 'train':
        args.datasets = DEFAULT_DATASETS

    chain = '训练' if args.source == 'train' else '推理/eval'
    print('=' * 70)
    print(f'视频/音频加载体检 — 复刻 Qwen2.5-Omni {chain}加载链')
    print('=' * 70)
    print(f'source     : {args.source} '
          f'({"训练集 mode==train, 帧 4~16" if args.source == "train" else "测试/验证集 eval filter, 帧 1~4"})')
    src_file = args.register_path if args.source == 'train' else args.eval_config_path
    print(f'cfg file   : {src_file}')
    print(f'datasets   : {args.datasets if args.datasets else "ALL (eval config)"}')
    print(f'env        : MAX_PIXELS={os.environ.get("MAX_PIXELS")} '
          f'FPS_MAX_FRAMES={os.environ.get("FPS_MAX_FRAMES")} '
          f'FPS_MIN_FRAMES={os.environ.get("FPS_MIN_FRAMES")} '
          f'USE_AUDIO_IN_VIDEO={os.environ.get("USE_AUDIO_IN_VIDEO")}')
    print(f'use_audio  : {use_audio} (sr={args.sampling_rate})')
    print(f'timeout    : {args.timeout}s   workers: {args.num_workers}   '
          f'limit/ds: {args.limit or "ALL"}   dedup: {not args.no_dedup}')
    print('=' * 70)

    t_enum = time.time()
    if args.source == 'train':
        tasks, per_ds = enumerate_videos(
            args.register_path, args.datasets, args.limit, args.num_proc,
            dedup=not args.no_dedup)
    else:
        tasks, per_ds = enumerate_videos_eval(
            args.eval_config_path, args.datasets, args.limit,
            dedup=not args.no_dedup)
    total = len(tasks)
    print(f'[ENUM] 共枚举 {total} 条 video 待检查 (用时 {round(time.time() - t_enum, 1)}s)\n')
    if total == 0:
        print('没有可检查的 video, 退出。')
        return

    os.makedirs(args.report_dir, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    bad_path = os.path.join(args.report_dir, f'bad_videos-{stamp}.txt')
    bad_f = open(bad_path, 'w', encoding='utf-8')
    bad_f.write(f'# video load check @ {stamp}\n')
    bad_f.write(f'# env MAX_PIXELS={os.environ.get("MAX_PIXELS")} '
                f'FPS_MAX_FRAMES={os.environ.get("FPS_MAX_FRAMES")} '
                f'USE_AUDIO_IN_VIDEO={os.environ.get("USE_AUDIO_IN_VIDEO")}\n')
    bad_f.write('# STATUS\tdataset\tpath\tdetail\n')
    bad_f.flush()

    ctx = mp.get_context('spawn')
    task_q = ctx.Queue()
    res_q = ctx.Queue()
    done_evt = ctx.Event()
    env_snapshot = {k: os.environ[k] for k in ENV_KEYS if k in os.environ}
    env_snapshot.update({k: v for k, v in os.environ.items()
                         if k in ('MAX_PIXELS', 'FPS_MAX_FRAMES', 'FPS_MIN_FRAMES',
                                  'USE_AUDIO_IN_VIDEO', 'ENABLE_AUDIO_OUTPUT',
                                  'VIDEO_MAX_PIXELS', 'VIDEO_TOTAL_PIXELS')})

    for t in tasks:
        task_q.put(t)

    def spawn(wid):
        p = ctx.Process(target=_worker,
                        args=(wid, task_q, res_q, done_evt, env_snapshot,
                              use_audio, args.sampling_rate),
                        daemon=True)
        p.start()
        return p

    procs = {wid: spawn(wid) for wid in range(args.num_workers)}
    inflight = {}          # wid -> (dataset, path, t_start)
    counted = set()        # 已计数的 path, 防超时竞态下重复计数
    n_ok = 0
    errors = []            # (dataset, path, detail)
    hangs = []             # (dataset, path)
    done = 0
    t_run = time.time()
    last_report = t_run

    while done < total:
        try:
            msg = res_q.get(timeout=1.0)
            kind, wid = msg[0], msg[1]
            if kind == 'ready':
                pass
            elif kind == 'fatal':
                print(f'[FATAL] worker#{wid} 初始化失败: {msg[4]} — 重启')
                if procs.get(wid) and procs[wid].is_alive():
                    procs[wid].terminate()
                procs[wid] = spawn(wid)
            elif kind == 'start':
                inflight[wid] = (msg[2], msg[3], time.time())
            elif kind in ('ok', 'error'):
                inflight.pop(wid, None)
                _, _, ds, path, detail = msg
                if path in counted:
                    continue
                counted.add(path)
                done += 1
                if kind == 'ok':
                    n_ok += 1
                else:
                    errors.append((ds, path, detail))
                    bad_f.write(f'ERROR\t{ds}\t{path}\t{detail}\n')
                    bad_f.flush()
                    print(f'[ERROR] {ds} {path}\n        {detail}')
        except pyqueue.Empty:
            pass

        # ---- 看门狗: kill 掉卡死超时的 worker ----
        now = time.time()
        for wid, (ds, path, t0) in list(inflight.items()):
            if now - t0 > args.timeout:
                if path not in counted:
                    counted.add(path)
                    done += 1
                    hangs.append((ds, path))
                    bad_f.write(f'HANG\t{ds}\t{path}\t>{args.timeout}s\n')
                    bad_f.flush()
                    print(f'[HANG]  {ds} {path}  (>{args.timeout}s, kill worker#{wid})')
                inflight.pop(wid, None)
                p = procs.get(wid)
                if p and p.is_alive():
                    p.terminate()
                    p.join(5)
                    if p.is_alive():
                        p.kill()
                        p.join()
                procs[wid] = spawn(wid)  # 重启干净 worker 继续

        # ---- 进度 ----
        if now - last_report >= 30:
            rate = done / max(1e-9, now - t_run)
            eta = (total - done) / rate if rate > 0 else float('inf')
            print(f'[PROG]  {done}/{total}  ok={n_ok} err={len(errors)} '
                  f'hang={len(hangs)}  {rate:.1f}/s  ETA~{eta/60:.1f}min  '
                  f'inflight={len(inflight)}')
            last_report = now

    done_evt.set()
    for p in procs.values():
        if p.is_alive():
            p.terminate()
    for p in procs.values():
        p.join(3)

    # ---- 汇总 ----
    bad_f.write(f'\n# SUMMARY total={total} ok={n_ok} '
                f'error={len(errors)} hang={len(hangs)}\n')
    bad_f.close()
    dur = time.time() - t_run
    print('\n' + '=' * 70)
    print(f'体检完成  用时 {dur/60:.1f}min')
    print(f'  总计  : {total}')
    print(f'  正常  : {n_ok}')
    print(f'  报错  : {len(errors)}  (解码/文件错误, 训练时会抛异常)')
    print(f'  卡死  : {len(hangs)}  (>{args.timeout}s 无响应, 这就是训练卡住的元凶)')
    print('=' * 70)
    if hangs:
        print('\n[卡死视频清单 — 优先处理这些]')
        for ds, path in hangs:
            print(f'  HANG  {ds}\t{path}')
    if errors:
        print(f'\n[报错视频清单 — 前 20 条]')
        for ds, path, detail in errors[:20]:
            print(f'  ERR   {ds}\t{path}\t{detail}')
        if len(errors) > 20:
            print(f'  ... 还有 {len(errors) - 20} 条, 详见报告文件')
    print(f'\n完整报告: {bad_path}')
    if not hangs and not errors:
        print('所有视频都能正常加载 — 卡顿可能不是视频加载导致 (考虑音频/显存/dataloader)。')


if __name__ == '__main__':
    main()
