"""
gun_detect.py
─────────────────────────────────────────────────────────────
Complete Gun Detection Pipeline
  1. Download video from YouTube  (--url)
  2. Run YOLOv8 + ByteTrack       (--video or downloaded file)
  3. Save annotated output video

Usage examples:
  # Download from YouTube then detect
  python gun_detect.py --url "https://youtube.com/watch?v=XXX" --model best.pt

  # Use existing local video
  python gun_detect.py --video test.mp4 --model best.pt

  # Download only, no inference
  python gun_detect.py --url "https://youtube.com/watch?v=XXX" --download-only

  # Full control
  python gun_detect.py --url "..." --model best.pt --quality 720 --conf 0.35 --trail 40 --no-show
─────────────────────────────────────────────────────────────
"""

import cv2
import torch
import argparse
import time
import sys
import subprocess
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO


# ══════════════════════════════════════════════════════════════════════════
# PART 1 — YouTube Download
# ══════════════════════════════════════════════════════════════════════════

def ensure_ytdlp():
    """Auto-install yt-dlp if not present."""
    try:
        import yt_dlp
        return True
    except ImportError:
        print('📦 yt-dlp not found — installing...')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'yt-dlp', '-q'])
        print('✅ yt-dlp installed\n')
        return True


def progress_hook(d):
    if d['status'] == 'downloading':
        percent = d.get('_percent_str', '?').strip()
        speed   = d.get('_speed_str',   '?').strip()
        eta     = d.get('_eta_str',     '?').strip()
        print(f'\r   [{percent}]  Speed: {speed}  ETA: {eta}        ',
              end='', flush=True)
    elif d['status'] == 'finished':
        print(f'\n✅ Download finished → merging/converting...')


def download_video(
    url        : str,
    output_dir : str = '.',
    quality    : str = '720',
    filename   : str = 'downloaded_video',
) -> str:
    """
    Download a YouTube video. Returns local .mp4 path.
    """
    ensure_ytdlp()
    import yt_dlp

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    format_map = {
        'best' : 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'worst': 'worstvideo+worstaudio/worst',
        '1080' : 'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best[height<=1080]',
        '720'  : 'bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]',
        '480'  : 'bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best[height<=480]',
        '360'  : 'bestvideo[height<=360][ext=mp4]+bestaudio[ext=m4a]/best[height<=360][ext=mp4]/best[height<=360]',
    }

    out_template = str(Path(output_dir) / f'{filename}.%(ext)s')

    ydl_opts = {
        'format'             : format_map.get(quality, format_map['720']),
        'outtmpl'            : out_template,
        'merge_output_format': 'mp4',
        'quiet'              : False,
        'no_warnings'        : True,
        'progress_hooks'     : [progress_hook],
        'postprocessors'     : [{
            'key'            : 'FFmpegVideoConvertor',
            'preferedformat' : 'mp4',
        }],
    }

    print('─' * 55)
    print('  ⬇️   VIDEO DOWNLOAD')
    print('─' * 55)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        print('🔍 Fetching video info...')
        info = ydl.extract_info(url, download=False)
        dur  = info.get('duration', 0)
        print(f'   Title    : {info["title"]}')
        print(f'   Channel  : {info.get("uploader", "N/A")}')
        print(f'   Duration : {dur}s  ({dur//60}m {dur%60}s)')
        print(f'   Quality  : {quality}p')
        print(f'   Save to  : {output_dir}\n')
        ydl.download([url])

    # Locate downloaded file
    candidates = (list(Path(output_dir).glob(f'{filename}*.mp4')) or
                  list(Path(output_dir).glob(f'{filename}*')))

    if not candidates:
        raise FileNotFoundError(
            f'Download seemed to finish but no file found in {output_dir}.'
        )

    video_path = str(candidates[0].resolve())
    size_mb    = candidates[0].stat().st_size / 1e6
    print(f'\n✅ Saved   : {video_path}')
    print(f'   Size    : {size_mb:.1f} MB\n')
    return video_path


# ══════════════════════════════════════════════════════════════════════════
# PART 2 — Tracking Helpers
# ══════════════════════════════════════════════════════════════════════════

def get_track_color(track_id: int):
    """Consistent BGR colour per track ID."""
    palette = [
        (0,   0,   220),
        (0,   165, 255),
        (0,   255, 255),
        (220, 0,   220),
        (255, 0,   0  ),
        (0,   220, 0  ),
        (180, 0,   180),
        (0,   128, 255),
    ]
    return palette[track_id % len(palette)]


def draw_track_trail(frame, trail: list, color: tuple, thickness: int = 2):
    """Draw a fading motion trail."""
    for i in range(1, len(trail)):
        if trail[i - 1] is None or trail[i] is None:
            continue
        alpha = i / len(trail)
        t     = max(1, int(thickness * alpha))
        cv2.line(frame, trail[i - 1], trail[i], color, t)


# ══════════════════════════════════════════════════════════════════════════
# PART 3 — Detection + Tracking
# ══════════════════════════════════════════════════════════════════════════

def detect_guns_in_video(
    video_path : str,
    model_path : str,
    output_path: str   = None,
    conf       : float = 0.30,
    iou        : float = 0.45,
    show       : bool  = True,
    save       : bool  = True,
    trail_len  : int   = 30,
):
    # ── Load model ────────────────────────────────────────────
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('─' * 55)
    print('  🔫  GUN DETECTION + BYTETRACK')
    print('─' * 55)
    print(f'  Device  : {device}')
    print(f'  Model   : {model_path}')

    model = YOLO(model_path)
    model.to(device)

    # ── Open video ────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video_path}')

    fps      = cap.get(cv2.CAP_PROP_FPS) or 30
    W        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps

    print(f'  Video   : {Path(video_path).name}')
    print(f'  Res     : {W}x{H}  |  FPS: {fps:.1f}  |  Duration: {duration:.1f}s')
    print(f'  Conf    : {conf}   |  IOU: {iou}       |  Trail: {trail_len} frames\n')

    # ── Output writer ─────────────────────────────────────────
    writer = None
    if save:
        if output_path is None:
            p           = Path(video_path)
            output_path = str(p.parent / f'{p.stem}_tracked{p.suffix}')
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps, (W, H)
        )
        print(f'  Output  : {output_path}')

    # ── State ─────────────────────────────────────────────────
    trails            = defaultdict(list)
    track_first_seen  = {}
    track_log         = defaultdict(list)
    all_track_ids     = set()
    detection_log     = []
    fps_list          = []
    frame_idx         = 0
    alert_frames_left = 0
    ALERT_DURATION    = int(fps * 1.5)

    print('\n🎬 Processing... (press Q to quit)\n')
    print(f'  {"Frame":<8} {"Progress":<10} {"FPS":<8} {"Tracks":<8} {"Dets"}')
    print('  ' + '─' * 45)

    # ── Main loop ─────────────────────────────────────────────
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0            = time.perf_counter()
        timestamp_sec = frame_idx / fps

        results = model.track(
            frame,
            conf    = conf,
            iou     = iou,
            persist = True,
            tracker = 'bytetrack.yaml',
            verbose = False,
        )[0]

        fps_list.append(1.0 / (time.perf_counter() - t0 + 1e-9))

        boxes     = results.boxes
        gun_count = 0

        if boxes is not None and len(boxes):
            gun_count         = len(boxes)
            alert_frames_left = ALERT_DURATION

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf_score      = box.conf[0].cpu().item()
                track_id        = int(box.id[0].cpu().item()) if box.id is not None else -1
                color           = get_track_color(track_id)
                cx, cy          = (x1 + x2) // 2, (y1 + y2) // 2

                # Trail
                trails[track_id].append((cx, cy))
                if len(trails[track_id]) > trail_len:
                    trails[track_id].pop(0)
                draw_track_trail(frame, trails[track_id], color, thickness=2)

                # Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label
                id_str      = f'#{track_id}' if track_id != -1 else '#?'
                label       = f'gun {id_str}  {conf_score:.2f}'
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.65, 1)
                cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
                cv2.putText(frame, label, (x1 + 4, y1 - 5),
                            cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)

                # Centroid dot
                cv2.circle(frame, (cx, cy), 4, color, -1)

                # Register
                if track_id not in track_first_seen:
                    track_first_seen[track_id] = frame_idx
                all_track_ids.add(track_id)

                track_log[track_id].append({
                    'frame'     : frame_idx,
                    'timestamp' : f'{timestamp_sec:.2f}s',
                    'confidence': round(conf_score, 3),
                    'bbox'      : [x1, y1, x2, y2],
                    'centroid'  : [cx, cy],
                })
                detection_log.append({
                    'frame'     : frame_idx,
                    'timestamp' : f'{timestamp_sec:.2f}s',
                    'track_id'  : track_id,
                    'confidence': round(conf_score, 3),
                    'bbox'      : [x1, y1, x2, y2],
                })

        # ── Alert overlay ─────────────────────────────────────
        if alert_frames_left > 0:
            cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 5)
            cv2.putText(frame, '!  GUN DETECTED', (20, 58),
                        cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 255), 4)
            cv2.putText(frame, '!  GUN DETECTED', (20, 58),
                        cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 1)
            alert_frames_left -= 1

        # ── HUD ───────────────────────────────────────────────
        current_fps   = fps_list[-1]
        mm            = int(timestamp_sec // 60)
        ss_val        = int(timestamp_sec % 60)
        progress      = frame_idx / max(total, 1) * 100
        total_dets    = len(detection_log)
        unique_tracks = len(all_track_ids)

        # Top-right panel
        cv2.rectangle(frame, (W - 210, 0), (W, 95), (0, 0, 0), -1)
        cv2.putText(frame, f'FPS   : {current_fps:.1f}',
                    (W - 200, 22), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 255, 0), 1)
        cv2.putText(frame, f'Guns  : {gun_count}',
                    (W - 200, 44), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 200, 255), 1)
        cv2.putText(frame, f'Tracks: {unique_tracks}',
                    (W - 200, 66), cv2.FONT_HERSHEY_PLAIN, 1.1, (200, 200, 255), 1)
        cv2.putText(frame, f'Total : {total_dets}',
                    (W - 200, 88), cv2.FONT_HERSHEY_PLAIN, 1.1, (200, 200, 200), 1)

        # Bottom bar
        cv2.rectangle(frame, (0, H - 32), (W, H), (0, 0, 0), -1)
        cv2.putText(frame, 'CAM-01',
                    (10, H - 10), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 255, 0), 1)
        cv2.putText(frame, f'{mm:02d}:{ss_val:02d}',
                    (85, H - 10), cv2.FONT_HERSHEY_PLAIN, 1.1, (200, 200, 200), 1)
        cv2.putText(frame, f'{progress:.1f}%',
                    (145, H - 10), cv2.FONT_HERSHEY_PLAIN, 1.1, (200, 200, 200), 1)

        # ── Write / show ──────────────────────────────────────
        if writer:
            writer.write(frame)

        if show:
            cv2.imshow('Gun Detection + Tracking  —  Q to quit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print('\n⏹  Stopped by user')
                break

        frame_idx += 1

        if frame_idx % 100 == 0:
            avg_fps = sum(fps_list[-100:]) / len(fps_list[-100:])
            print(f'  {frame_idx:<8} {progress:>6.1f}%    '
                  f'{avg_fps:<8.1f} {unique_tracks:<8} {total_dets}')

    # ── Cleanup ───────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ── Summary ───────────────────────────────────────────────
    avg_fps      = sum(fps_list) / len(fps_list) if fps_list else 0
    frames_w_gun = len(set(d['frame'] for d in detection_log))

    print('\n' + '═' * 55)
    print('  🔫  GUN DETECTION + TRACKING — RESULTS')
    print('═' * 55)
    print(f'  Video            : {Path(video_path).name}')
    print(f'  Frames processed : {frame_idx}')
    print(f'  Avg FPS          : {avg_fps:.1f}')
    print(f'  Total detections : {len(detection_log)}')
    print(f'  Frames with guns : {frames_w_gun}')
    print(f'  Unique tracks    : {len(all_track_ids)}')
    print(f'  Detection rate   : {frames_w_gun / max(frame_idx, 1) * 100:.1f}% of frames')
    if output_path:
        print(f'  Output saved     : {output_path}')
    print('═' * 55)

    # Per-track table
    if track_log:
        print('\n📋 Per-Track Summary:')
        print(f'  {"ID":<6} {"First seen":<14} {"Detections":<12} {"Avg Conf"}')
        print('  ' + '─' * 46)
        for tid in sorted(track_log.keys()):
            entries  = track_log[tid]
            avg_conf = sum(e['confidence'] for e in entries) / len(entries)
            print(f'  #{tid:<5} {entries[0]["timestamp"]:<14} {len(entries):<12} {avg_conf:.3f}')

    if detection_log:
        print('\n📋 Detection Log (first 20):')
        print(f'  {"Frame":<8} {"Time":<10} {"ID":<6} {"Conf":<8} {"BBox"}')
        print('  ' + '─' * 55)
        for d in detection_log[:20]:
            print(f'  {d["frame"]:<8} {d["timestamp"]:<10} '
                  f'#{d["track_id"]:<5} {d["confidence"]:<8} {d["bbox"]}')
        if len(detection_log) > 20:
            print(f'  ... and {len(detection_log) - 20} more')

    return detection_log, track_log


# ══════════════════════════════════════════════════════════════════════════
# PART 4 — Entry Point
# ══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Gun Detection Pipeline — Download + Detect + Track',
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  # Download from YouTube then detect
  python gun_detect.py --url "https://youtube.com/watch?v=XXX" --model best.pt

  # Use existing local video
  python gun_detect.py --video test.mp4 --model best.pt

  # Download only (no inference)
  python gun_detect.py --url "https://youtube.com/watch?v=XXX" --download-only

  # Custom quality + confidence
  python gun_detect.py --url "..." --model best.pt --quality 480 --conf 0.4 --trail 50 --no-show
        """
    )

    # Input — mutually exclusive
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--url',   type=str, default=None,
                     help='YouTube URL to download and process')
    src.add_argument('--video', type=str, default=None,
                     help='Path to existing local video file')

    # Model
    parser.add_argument('--model',
                        type=str, default=None,
                        help='Path to YOLOv8 best.pt (required for inference)')

    # Download options
    parser.add_argument('--quality',
                        type=str, default='720',
                        choices=['360', '480', '720', '1080', 'best', 'worst'],
                        help='Download quality (default: 720)')
    parser.add_argument('--download-dir',
                        type=str, default='.',
                        help='Folder to save downloaded video (default: current dir)')
    parser.add_argument('--download-only',
                        action='store_true',
                        help='Download only — skip detection')

    # Detection options
    parser.add_argument('--output',   type=str,   default=None,  help='Output video path')
    parser.add_argument('--conf',     type=float, default=0.30,  help='Confidence threshold')
    parser.add_argument('--iou',      type=float, default=0.45,  help='IOU threshold')
    parser.add_argument('--trail',    type=int,   default=30,    help='Trail length in frames')
    parser.add_argument('--no-show',  action='store_true',       help='Disable live preview')
    parser.add_argument('--no-save',  action='store_true',       help='Do not save output video')

    args = parser.parse_args()

    # Validate
    if args.url is None and args.video is None:
        parser.error('Provide either --url (YouTube) or --video (local file)')
    if not args.download_only and args.model is None:
        parser.error('--model is required for inference (or use --download-only)')

    # ── Step 1: Resolve video path ────────────────────────────
    if args.url:
        video_path = download_video(
            url        = args.url,
            output_dir = args.download_dir,
            quality    = args.quality,
            filename   = 'downloaded_video',
        )
    else:
        video_path = args.video
        if not Path(video_path).exists():
            raise FileNotFoundError(f'Video not found: {video_path}')

    # ── Step 2: Detect + Track ────────────────────────────────
    if not args.download_only:
        detect_guns_in_video(
            video_path  = video_path,
            model_path  = args.model,
            output_path = args.output,
            conf        = args.conf,
            iou         = args.iou,
            show        = not args.no_show,
            save        = not args.no_save,
            trail_len   = args.trail,
        )
    else:
        print(f'\n✅ Download complete: {video_path}')
        print('   Run without --download-only to process it.')
