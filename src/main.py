"""Terminal entry point for Basira-AI."""

import argparse
import sys


def show_capture(raw_image, annotated_image):
    import cv2

    if annotated_image is None:
        title = "Basira-AI | Image de la RealSense"
        preview = raw_image
    else:
        title = "Basira-AI | RealSense a gauche | Image annotee a droite"
        preview = cv2.hconcat([raw_image, annotated_image])
    clicked = False

    def close_on_click(event, _x, _y, _flags, _param):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONUP:
            clicked = True

    cv2.imshow(title, preview)
    try:
        cv2.setMouseCallback(title, close_on_click)
        print("Clique sur l'image ou sur la croix pour revenir au terminal.", flush=True)
        while not clicked:
            if cv2.waitKey(50) >= 0:
                break
            try:
                visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if visible < 1:
                break
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Basira-AI, assistance visuelle à la demande")
    parser.add_argument("--once", action="store_true", help="Traiter une seule demande")
    parser.add_argument("--show-image", action="store_true", help="Afficher la capture et l'image annotée")
    args = parser.parse_args()

    try:
        from src.application import load_application

        print("Chargement de Whisper…", flush=True)
        application = load_application()
    except Exception as exc:
        print(f"Impossible de démarrer Basira-AI. {exc}", file=sys.stderr)
        return 1

    try:
        while input("Entrée pour une demande, Q pour quitter. ").strip().lower() != "q":
            try:
                result = application.ask()
                print(result["response"])
                for error in result["errors"]:
                    print(error, file=sys.stderr)
                if args.show_image:
                    show_capture(result["snapshot"].image, result.get("annotated_image"))
                if args.once:
                    return int(bool(result["errors"]))
            except Exception as exc:
                print(f"Demande interrompue. {exc}", file=sys.stderr)
                if args.once:
                    return 1
    except (EOFError, KeyboardInterrupt):
        print("\nBasira-AI arrêté.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
