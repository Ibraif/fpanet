"""Synthetic SIIM-ACR look-alikes for testing: PNG layout and DICOM + RLE layout."""
import sys, numpy as np, cv2
from pathlib import Path

rng = np.random.default_rng(0)

def fake_xray(n=1024):
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = 60 + 90 * np.exp(-((xx - .5) ** 2) / .08)          # mediastinum
    for cx in (.3, .7):                                        # lungs darker
        img -= 50 * np.exp(-(((xx - cx) / .16) ** 2 + ((yy - .5) / .3) ** 2))
    for k in range(10):                                         # ribs
        img += 25 * np.exp(-((yy - .15 - k * .075 - .05 * np.abs(xx - .5)) / .01) ** 2)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

def fake_mask(n=1024, frac=None):
    m = np.zeros((n, n), np.uint8)
    side = rng.choice([.22, .78]); r = int(n * frac)
    cv2.ellipse(m, (int(side * n), int(.3 * n)), (max(r // 3, 4), max(r, 8)), 0, 0, 360, 255, -1)
    return m

def mask2rle(img, width, height):
    # inverse of the SIIM rle2mask (column major, relative starts)
    rle, last, run, cur = [], 0, -1, 0
    flat = img.T.flatten()
    for i, v in enumerate(flat):
        if v > 0 and run < 0:
            run = i
        elif v == 0 and run >= 0:
            rle += [run - last, i - run]; last = i; run = -1
    if run >= 0:
        rle += [run - last, len(flat) - run]
    return " ".join(map(str, rle)) if rle else "-1"

def png_layout(root, n=60):
    im, ms = root / "siim-acr-pneumothorax" / "png_images", root / "siim-acr-pneumothorax" / "png_masks"
    im.mkdir(parents=True); ms.mkdir(parents=True)
    for i in range(n):
        name = f"{i}_train_{int(i % 4 == 0)}_.png"
        cv2.imwrite(str(im / name), cv2.cvtColor(fake_xray(), cv2.COLOR_GRAY2BGR))
        m = fake_mask(frac=rng.uniform(.03, .25)) if i % 4 == 0 else np.zeros((1024, 1024), np.uint8)
        cv2.imwrite(str(ms / name), m)

def dicom_layout(root, n=24):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d = root / "siim" / "dicom-images-train" / "a" / "b"; d.mkdir(parents=True)
    rows = ["ImageId, EncodedPixels"]
    for i in range(n):
        uid = f"1.2.276.0.7230010.3.1.4.{i}"
        meta = FileMetaDataset(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"; meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(d / f"{uid}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Rows = ds.Columns = 1024; ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 8; ds.BitsStored = 8; ds.HighBit = 7; ds.PixelRepresentation = 0
        ds.PixelData = fake_xray().tobytes(); ds.save_as(str(d / f"{uid}.dcm"), enforce_file_format=True)
        if i % 3 == 0:
            m = cv2.resize(fake_mask(frac=.1), (1024, 1024))
            rows.append(f"{uid}, {mask2rle(m, 1024, 1024)}")
            rows.append(f"{uid}, {mask2rle(np.roll(m, 200, axis=0), 1024, 1024)}")   # two regions, one image
        else:
            rows.append(f"{uid}, -1")
    (root / "siim" / "train-rle.csv").write_text("\n".join(rows))

if __name__ == "__main__":
    kind, root = sys.argv[1], Path(sys.argv[2])
    (png_layout if kind == "png" else dicom_layout)(root)
    print("made", kind, root)
