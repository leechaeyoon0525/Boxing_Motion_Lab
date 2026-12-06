
from pathlib import Path

from p1_extract_local_videos import extract_3d_keypoints


ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data" / "extra_videos" / "attack"
OUTPUT_DIR = ROOT / "data" / "extra_keypoints" / "attack"

VIDEO_NAMES = [
    "Attack_Extra_01.mp4",
    "Attack_Extra_02.mp4",
    "Attack_Extra_03.mp4",
    "Attack_Extra_04.mp4"
]


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("EXTRA ATTACK KEYPOINT EXTRACTION")
    print("=" * 60)

    success = []
    skipped = []
    failed = []

    for name in VIDEO_NAMES:

        video_path = VIDEO_DIR / name

        output_path = (
            OUTPUT_DIR
            / f"{video_path.stem}.npz"
        )

        if not video_path.is_file():

            print("[FAILED] Video not found:", name)

            failed.append(name)

            continue

        if output_path.exists():

            print("[SKIPPED] Existing NPZ:", output_path.name)

            skipped.append(name)

            continue

        try:

            extract_3d_keypoints(
                video_path,
                output_path
            )

            success.append(name)

        except Exception as error:

            print("[FAILED]", name, error)

            failed.append(name)

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE")
    print("=" * 60)

    print("Success:", len(success))
    print("Skipped:", len(skipped))
    print("Failed:", len(failed))

    print("Output directory:", OUTPUT_DIR)

    if failed:

        print("Failed videos:", failed)

        raise SystemExit(1)

    print("Original datasets were not modified.")


if __name__ == "__main__":
    main()