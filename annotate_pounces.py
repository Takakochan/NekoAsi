"""録画した動画を見ながら、Vino が飛びかかった瞬間にキーを押してタイムライン上に印をつける。

プレイ中にその場でスコアを付ける方式（record_session.py --log や play_session_continuous.py の
0〜3スコア）は、Vino の世話に気を取られて正確に付けられないことが分かった
（flutter_01 を実際にコマ送りで確認したら、スコアは「構えた」だったのに本当は跳んでいた、など）。
代わりに、録画をあとから見返して、正確な時刻と強さを記録する。

使い方:
  python3 annotate_pounces.py --session sessions/20261019_104043 --rotate 180

操作（起動時にも表示される）:
  スペース   : 再生/一時停止
  a / d     : 1秒戻す/進める
  , / .     : 一時停止中だけ、1コマ戻す/進める
  1 / 2 / 3 : その瞬間を飛びかかりとして記録する（1=軽く手を出した、2=ちゃんと跳んだ、3=全力で跳んだ）
  u         : このセッションでさっき付けた記録を1つ取り消す
  q         : 保存して終了

出力:
  recordings/pounce_marks.csv に1行ずつ追記する（session, file, pattern, video_time, unix_time, intensity）
  file・pattern は sessions/<session>_events.csv の approach_start〜play_end と時刻を突き合わせて自動で埋める
"""
import argparse
import csv
from pathlib import Path

import cv2

from camera import apply_rotation

INTENSITY_KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3}
INTENSITY_NAMES = {1: "軽く手を出した", 2: "ちゃんと跳んだ", 3: "全力で跳んだ"}
FIELDS = ["session", "file", "pattern", "video_time", "unix_time", "intensity"]


def find_pattern(events: list[dict], t: float) -> tuple[str, str]:
    """時刻 t が含まれるテイク（approach_start〜play_end）を探す。無ければ空文字"""
    for ev in events:
        if not ev["play_start"] or not ev["play_end"]:
            continue
        start = float(ev["approach_start"] or ev["play_start"])
        end = float(ev["play_end"])
        if start <= t <= end:
            return ev["file"], ev["pattern"]
    return "", ""


def goto(cap: cv2.VideoCapture, target_idx: int, n_total: int):
    """target_idx のフレームへシークして読む。範囲外はクリップする"""
    target_idx = max(0, min(target_idx, n_total - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    return target_idx, (frame if ok else None)


def main() -> None:
    p = argparse.ArgumentParser(description="録画を見ながら飛びかかりの瞬間に印をつける")
    p.add_argument("--session", required=True, help="例: sessions/20261019_104043（拡張子なし）")
    p.add_argument(
        "--rotate", choices=["cw", "ccw", "180"], default=None,
        help="録画時の回転設定が間違っていた映像を、表示時に補正する",
    )
    p.add_argument("--speed", type=float, default=1.0, help="再生速度の倍率（0.5で半分の速さ）")
    p.add_argument("--out", default="recordings/pounce_marks.csv")
    p.add_argument(
        "--fresh", action="store_true",
        help="開始前に、このセッション（--session）の記録を出力ファイルから全部消してからやり直す",
    )
    args = p.parse_args()

    session = Path(args.session)
    video_path = session.with_suffix(".mp4")
    frame_rows = list(csv.DictReader(session.with_name(session.name + "_frames.csv").open()))
    frame_times = [float(r["time"]) for r in frame_rows]
    video_start = frame_times[0]
    events = list(csv.DictReader(session.with_name(session.name + "_events.csv").open()))
    n_total = len(frame_times)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.fresh and out_path.exists():
        rows = list(csv.DictReader(out_path.open()))
        kept = [r for r in rows if r["session"] != session.name]
        removed = len(rows) - len(kept)
        with out_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(kept)
        print(f"--fresh: {session.name} の過去の記録を{removed}件消しました")

    new_file = not out_path.exists()
    out = out_path.open("a", newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        out.flush()

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_1s = max(1, round(fps))
    play_delay = max(1, int(1000 / (fps * max(args.speed, 0.05))))

    print("スペース:再生/一時停止  a/d:1秒戻す/進める  ,/.:一時停止中に1コマ戻す/進める")
    print("1/2/3:飛びかかりを記録（弱→強）  u:さっきの記録を取り消す  q:保存して終了")

    frame_idx = -1
    frame = None
    paused = False
    marks_this_run: list[dict] = []

    while True:
        if frame is not None:
            idx = max(frame_idx, 0)
            t = frame_times[min(idx, n_total - 1)]
            vt = t - video_start
            _, pattern = find_pattern(events, t)
            disp = apply_rotation(frame, args.rotate)
            status = "一時停止" if paused else "再生中"
            label = f"{vt:6.2f}s  {pattern or '(切替中)'}  記録{len(marks_this_run)}件  [{status}]"
            cv2.putText(disp, label, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 220, 40), 2)
            cv2.imshow("annotate_pounces (qで保存して終了)", disp)

        key = cv2.waitKey(0 if paused else play_delay) & 0xFF

        if key == 255:  # タイムアウト（キー入力なし）→再生中なら次のフレームへ
            if not paused:
                ok, frame = cap.read()
                if ok:
                    frame_idx += 1
                else:
                    paused = True  # 動画の最後
            continue

        if key == ord("q"):
            break
        elif key == 32:  # スペース
            paused = not paused
        elif key in INTENSITY_KEYS:
            intensity = INTENSITY_KEYS[key]
            idx = max(frame_idx, 0)
            t = frame_times[min(idx, n_total - 1)]
            file_, pattern = find_pattern(events, t)
            row = {
                "session": session.name, "file": file_, "pattern": pattern,
                "video_time": f"{t - video_start:.3f}", "unix_time": f"{t:.4f}",
                "intensity": intensity,
            }
            writer.writerow(row)
            out.flush()
            marks_this_run.append(row)
            print(f"  記録: {row['video_time']}秒  {pattern or '?'}  強さ{intensity}（{INTENSITY_NAMES[intensity]}）")
        elif key == ord("u"):
            if not marks_this_run:
                print("  このセッションではまだ何も記録していないので取り消せません")
            else:
                removed = marks_this_run.pop()
                out.close()
                lines = out_path.read_text().splitlines()
                lines.pop()
                out_path.write_text("\n".join(lines) + "\n")
                out = out_path.open("a", newline="")
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                print(f"  取り消し: {removed['video_time']}秒 強さ{removed['intensity']}")
        elif key == ord(",") and paused:
            frame_idx, frame = goto(cap, frame_idx - 1, n_total)
        elif key == ord(".") and paused:
            ok, frame = cap.read()
            if ok:
                frame_idx += 1
        elif key == ord("a"):
            frame_idx, frame = goto(cap, frame_idx - step_1s, n_total)
        elif key == ord("d"):
            frame_idx, frame = goto(cap, frame_idx + step_1s, n_total)

    out.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"保存しました: {out_path}（今回 {len(marks_this_run)} 件）")


if __name__ == "__main__":
    main()
