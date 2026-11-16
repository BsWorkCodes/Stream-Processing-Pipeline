import argparse

import cv2

from stream_processor.utils.logger import log

clicked = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 2:
        clicked.append((x, y))
        log.info(f"Point {len(clicked)}: ({x}, {y})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        log.error("Cannot read frame")
        return

    cv2.namedWindow("Calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Calibrate", on_click)

    while True:
        vis = frame.copy()
        for p in clicked:
            cv2.circle(vis, p, 6, (0, 0, 255), -1)
        if len(clicked) == 2:
            cv2.line(vis, clicked[0], clicked[1], (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"line: [{clicked[0][0]}, {clicked[0][1]}, {clicked[1][0]}, {clicked[1][1]}]",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
        cv2.imshow("Calibrate", vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            clicked.clear()

    cv2.destroyAllWindows()
    if len(clicked) == 2:
        log.info(
            f"Add this to config.yaml: line: [{clicked[0][0]}, {clicked[0][1]}, {clicked[1][0]}, {clicked[1][1]}]"
        )


if __name__ == "__main__":
    main()
