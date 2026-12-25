import sys
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp


def dice_overlap(mask1, mask2):
    # helper to check how closely two predicted masks match (0 to 1)
    intersection = (mask1 * mask2).sum()
    return (2.0 * intersection + 1e-6) / (mask1.sum() + mask2.sum() + 1e-6)


def predict_hc(image_path, weights_path="large.pt", encoder="resnet34", pixel_size=0.15):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load the trained U-Net model
    model = smp.Unet(encoder_name=encoder, in_channels=1, classes=1).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    # read ultrasound image in grayscale and save its real height & width
    raw_img = cv2.imread(image_path, 0)
    if raw_img is None:
        print(f"Error: could not open image '{image_path}'")
        return

    orig_h, orig_w = raw_img.shape
    img = cv2.resize(raw_img, (384, 256)) / 255.0

    # make 3 versions of the scan to test if the model gives consistent answers:
    # 1. normal scan, 2. left-right mirror flip, 3. slightly brighter scan
    img_flip = np.fliplr(img).copy()
    img_bright = np.clip(img * 1.15, 0, 1)
    views = [img, img_flip, img_bright]

    masks = []
    with torch.no_grad():
        for idx, view in enumerate(views):
            # model expects shape (batch, channel, height, width)
            tensor_in = torch.tensor(view, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            pred = (torch.sigmoid(model(tensor_in)) > 0.5).cpu().numpy()[0, 0]

            # if we flipped the input image, flip its output mask back so all 3 line up
            if idx == 1:
                pred = np.fliplr(pred)
            masks.append(pred.astype(np.float32))

    # check agreement between the normal prediction and the two tweaked ones
    score_flip = dice_overlap(masks[0], masks[1])
    score_bright = dice_overlap(masks[0], masks[2])
    reliability = float((score_flip + score_bright) / 2.0)

    # average all 3 masks together for a cleaner final boundary
    final_mask = (np.mean(masks, axis=0) > 0.5).astype(np.uint8) * 255

    # find outer edges and pick the biggest white region (the fetal head)
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        print(f"No head detected | Reliability: {reliability:.3f} -> FLAGGED")
        return

    head_contour = max(contours, key=cv2.contourArea)
    if len(head_contour) < 5:
        # fitEllipse needs at least 5 boundary points to work
        print(f"Contour too small to fit ellipse | Reliability: {reliability:.3f} -> FLAGGED")
        return

    # fit an oval around the head and get its width & height in resized pixels
    _, (w, h), _ = cv2.fitEllipse(head_contour)

    # scale pixel diameters back to original image size, divide by 2 for radius, then multiply by mm/pixel
    a = (w / 2.0) * (orig_w / 384.0) * pixel_size
    b = (h / 2.0) * (orig_h / 256.0) * pixel_size

    # Ramanujan's formula for the perimeter of an ellipse
    hc_mm = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))

    status = "TRUSTWORTHY" if reliability >= 0.92 else "FLAGGED (check scan manually)"
    print(f"Head Circumference: {hc_mm:.2f} mm | Reliability: {reliability:.3f} -> {status}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("How to run: python predict.py <image_path> [pixel_size_mm]")
        sys.exit(1)

    img_file = sys.argv[1]
    px_mm = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    predict_hc(img_file, pixel_size=px_mm)
