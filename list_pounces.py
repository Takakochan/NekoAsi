"""analyze_session.py が検出した「飛びかかり候補」の時刻を、動画の再生位置（秒）で一覧表示する
（手動で動画を見て確認するため。YOLOは再実行せず、保存済みのトレースCSVを使う。
 標準ライブラリだけで動くので、lerobot環境を起動しなくてもよい）

使い方:
  python list_pounces.py --session sessions/20261019_104043 --trace-dir recordings/video_traces_speed500 --pounce-speed 500

  # ターミナルでforループに渡す用（"動画パス 秒数" だけを1行ずつ出す）
  python list_pounces.py --session sessions/20261019_104043 --trace-dir recordings/video_traces_speed500 --pounce-speed 500 --simple
"""
import argparse
import csv
from pathlib import Path

# analyze_session.py の resample_trace/find_pounces と同じロジック。
# そのままimportすると analyze_session.py の ultralytics(YOLO) 読み込みが付いてきて
# lerobot環境が必須になってしまうため、保存済みCSVの再計算だけのこのスクリプトでは
# 標準ライブラリだけで動くようにここに複製している。


def resample_trace(trace: list[tuple[float, float, float, float]], dt: float = 1 / 15, max_gap: float = 0.3):
    if len(trace) < 2:
        return []
    n = len(trace)
    t0, tn = trace[0][0], trace[-1][0]
    out = []
    gi = 1
    grid_t = t0
    while grid_t < tn:
        while gi < n - 1 and trace[gi][0] < grid_t:
            gi += 1
        ta, xa, ya, da = trace[gi - 1]
        tb, xb, yb, db = trace[gi]
        if tb - ta <= max_gap:
            frac = 0.0 if tb == ta else (grid_t - ta) / (tb - ta)
            out.append((grid_t, xa + frac * (xb - xa), ya + frac * (yb - ya), da + frac * (db - da)))
        grid_t += dt
    return out


def find_pounces(
    trace: list[tuple[float, float, float, float]],
    speed_threshold: float,
    min_gap: float,
    size_threshold: float | None = None,
) -> list[float]:
    resampled = resample_trace(trace)
    pounces = []
    last_t = None
    for (t0, x0, y0, d0), (t1, x1, y1, d1) in zip(resampled, resampled[1:]):
        dt = t1 - t0
        if dt <= 0:
            continue
        speed = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / dt
        size_speed = abs(d1 - d0) / dt
        triggered = speed >= speed_threshold or (size_threshold is not None and size_speed >= size_threshold)
        if triggered and (last_t is None or t1 - last_t >= min_gap):
            pounces.append(t1)
            last_t = t1
    return pounces


def main() -> None:
    p = argparse.ArgumentParser(description="飛びかかり候補の時刻を動画内の秒数で表示する")
    p.add_argument("--session", required=True, help="例: sessions/20261019_104043（拡張子なし）")
    p.add_argument("--trace-dir", default="recordings/video_traces")
    p.add_argument("--pounce-speed", type=float, default=1200.0)
    p.add_argument(
        "--box-size-speed", type=float, default=None,
        help="矩形の大きさ（対角線）の変化の速さの閾値(px/秒)。トレースCSVにdiag列が無い場合は無視される",
    )
    p.add_argument("--min-gap", type=float, default=0.5)
    p.add_argument("--only", nargs="+", help="このファイル名だけ表示する")
    p.add_argument("--simple", action="store_true", help="「動画パス 秒数」だけを1行ずつ出す（forループ用）")
    args = p.parse_args()

    session = Path(args.session)
    frame_rows = list(csv.DictReader(session.with_name(session.name + "_frames.csv").open()))
    video_start = float(frame_rows[0]["time"])

    events = list(csv.DictReader(session.with_name(session.name + "_events.csv").open()))
    if args.only:
        events = [e for e in events if e["file"] in args.only]

    trace_dir = Path(args.trace_dir)
    video_path = session.with_suffix(".mp4")
    found_any = False
    for ev in events:
        trace_path = trace_dir / f"{Path(ev['file']).stem}.csv"
        if not trace_path.exists():
            continue
        trace = [
            (float(r["time"]), float(r["cx"]), float(r["cy"]), float(r.get("diag") or 0.0))
            for r in csv.DictReader(trace_path.open())
        ]
        pounces = find_pounces(trace, args.pounce_speed, args.min_gap, args.box_size_speed)
        if not pounces:
            continue
        found_any = True
        if args.simple:
            for t in pounces:
                print(f"{video_path} {t - video_start:.2f}")
            continue
        print(f"{ev['file']}（{ev['pattern']}）:")
        for t in pounces:
            print(f"  動画内 {t - video_start:.2f} 秒あたり")

    if not found_any and not args.simple:
        print("飛びかかり候補なし（閾値 {:.0f}px/秒、min-gap {:.1f}秒）".format(args.pounce_speed, args.min_gap))


if __name__ == "__main__":
    main()
