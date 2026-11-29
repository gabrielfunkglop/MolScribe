"""MolScribe's own training-time image transforms, written for the albumentations 2.x API.

Upstream wrote these for albumentations 1.1.0, whose ``update_params(params, **kwargs)`` hook
albumentations 2.x no longer calls: under 2.x the upstream CropWhite and PadWhite silently did
nothing. Data-dependent parameters now come from ``get_params_dependent_on_data``, and keypoints
arrive as one (N, >=2) array instead of one tuple per point.

The geometry is kept exactly as upstream's, including SafeRotate enlarging the canvas so that
nothing is cut off and its keypoint arithmetic. Random draws use the global ``random`` module as
upstream did, so ``seed_torch`` in train.py still seeds them.

These transforms are only used for training (molscribe.dataset); inference uses
molscribe.transforms.
"""
import math
import random

import albumentations as A
import cv2
import numpy as np


def safe_rotate_enlarged_img_size(angle: float, rows: int, cols: int):
    """Size (rows, cols) of the canvas that holds an image rotated by `angle` degrees.
    As albumentations 1.1.0's function of the same name."""
    deg_angle = abs(angle)
    angle = np.deg2rad(deg_angle % 90)
    r_cols = cols * np.cos(angle) + rows * np.sin(angle)
    r_rows = cols * np.sin(angle) + rows * np.cos(angle)
    # the above holds for 0-90 degrees; for 90-180 the rows and cols are swapped
    if deg_angle > 90:
        return int(r_cols), int(r_rows)
    return int(r_rows), int(r_cols)


def safe_rotate(img, angle=0, interpolation=cv2.INTER_LINEAR, value=None, border_mode=cv2.BORDER_REFLECT_101):
    """Rotate `img` by `angle` degrees onto an enlarged canvas, so that no part is cut off."""
    old_rows, old_cols = img.shape[:2]
    # getRotationMatrix2D needs coordinates in reverse order (width, height) compared to shape
    image_center = (old_cols / 2, old_rows / 2)
    new_rows, new_cols = safe_rotate_enlarged_img_size(angle=angle, rows=old_rows, cols=old_cols)
    rotation_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    # shift the image to create padding
    rotation_mat[0, 2] += new_cols / 2 - image_center[0]
    rotation_mat[1, 2] += new_rows / 2 - image_center[1]
    return cv2.warpAffine(img, M=rotation_mat, dsize=(new_cols, new_rows), flags=interpolation,
                          borderMode=border_mode, borderValue=value)


def keypoints_safe_rotate(keypoints, angle, rows, cols):
    """Move (N, >=2) xy keypoints as `safe_rotate` moves the image.

    Same arithmetic as upstream's keypoint_safe_rotate on albumentations 1.1.0, including the
    truncation to whole pixels before rotating about the centre of the enlarged canvas."""
    keypoints = np.array(keypoints, dtype=np.float64, copy=True)
    if len(keypoints) == 0:
        return keypoints
    new_rows, new_cols = safe_rotate_enlarged_img_size(angle=angle, rows=rows, cols=cols)
    col_diff = (new_cols - cols) / 2
    row_diff = (new_rows - rows) / 2
    xy = np.stack([np.trunc(keypoints[:, 0] + col_diff), np.trunc(keypoints[:, 1] + row_diff)], axis=1)
    matrix = cv2.getRotationMatrix2D(((new_cols - 1) * 0.5, (new_rows - 1) * 0.5), angle, 1.0)
    keypoints[:, :2] = cv2.transform(xy[None], matrix)[0]
    if keypoints.shape[1] > 2:  # albumentations 2.x keeps (x, y, angle, scale, ...)
        keypoints[:, 2] += math.radians(angle)
    return keypoints


class SafeRotate(A.DualTransform):
    """Rotate by a random angle in [-limit, limit] onto an enlarged canvas (nothing is cut off).

    Unlike albumentations' own SafeRotate, which shrinks the image to fit the original frame,
    this keeps the drawing's scale; CropWhite and Resize later in the pipeline set the size."""

    def __init__(self, limit=90, interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_REFLECT_101,
                 value=None, p=0.5):
        super().__init__(p=p)
        self.limit = (-limit, limit) if np.isscalar(limit) else tuple(limit)
        self.interpolation = interpolation
        self.border_mode = border_mode
        self.value = value

    def get_params_dependent_on_data(self, params, data):
        rows, cols = params["shape"][:2]
        return {"angle": random.uniform(self.limit[0], self.limit[1]), "rows": rows, "cols": cols}

    def apply(self, img, angle=0, **params):
        return safe_rotate(img, angle=angle, interpolation=self.interpolation, value=self.value,
                           border_mode=self.border_mode)

    def apply_to_keypoints(self, keypoints, angle=0, rows=0, cols=0, **params):
        return keypoints_safe_rotate(keypoints, angle, rows, cols)

    def get_transform_init_args_names(self):
        return ("limit", "interpolation", "border_mode", "value")


def white_crop_box(img, value=(255, 255, 255)):
    """(top, bottom, left, right) margins of `img` that hold only `value`; zeros if all of it does.
    Leaves at least one row and one column, as upstream's CropWhite did."""
    height, width = img.shape[:2]
    x = (img != np.asarray(value, dtype=img.dtype)).sum(axis=2)
    if x.sum() == 0:
        return 0, 0, 0, 0
    rows = np.flatnonzero(x.sum(axis=1))
    cols = np.flatnonzero(x.sum(axis=0))
    return int(rows[0]), int(height - rows[-1] - 1), int(cols[0]), int(width - cols[-1] - 1)


class CropWhite(A.DualTransform):
    """Crop the white margins away, then pad `pad` white pixels on every side."""

    def __init__(self, value=(255, 255, 255), pad=0, p=1.0):
        super().__init__(p=p)
        assert pad >= 0
        self.value = value
        self.pad = pad

    def get_params_dependent_on_data(self, params, data):
        top, bottom, left, right = white_crop_box(data["image"], self.value)
        return {"crop_top": top, "crop_bottom": bottom, "crop_left": left, "crop_right": right}

    def apply(self, img, crop_top=0, crop_bottom=0, crop_left=0, crop_right=0, **params):
        height, width = img.shape[:2]
        img = img[crop_top:height - crop_bottom, crop_left:width - crop_right]
        return cv2.copyMakeBorder(img, self.pad, self.pad, self.pad, self.pad,
                                  borderType=cv2.BORDER_CONSTANT, value=self.value)

    def apply_to_keypoints(self, keypoints, crop_top=0, crop_left=0, **params):
        keypoints = np.array(keypoints, dtype=np.float64, copy=True)
        if len(keypoints) == 0:
            return keypoints
        keypoints[:, 0] += self.pad - crop_left
        keypoints[:, 1] += self.pad - crop_top
        return keypoints

    def get_transform_init_args_names(self):
        return ("value", "pad")


class PadWhite(A.DualTransform):
    """Pad one randomly chosen side with up to `pad_ratio` of the image size of white."""

    def __init__(self, pad_ratio=0.2, p=0.5, value=(255, 255, 255)):
        super().__init__(p=p)
        self.pad_ratio = pad_ratio
        self.value = value

    def get_params_dependent_on_data(self, params, data):
        height, width = params["shape"][:2]
        pads = {"pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0}
        side = random.randrange(4)
        if side == 0:
            pads["pad_top"] = int(height * self.pad_ratio * random.random())
        elif side == 1:
            pads["pad_bottom"] = int(height * self.pad_ratio * random.random())
        elif side == 2:
            pads["pad_left"] = int(width * self.pad_ratio * random.random())
        else:
            pads["pad_right"] = int(width * self.pad_ratio * random.random())
        return pads

    def apply(self, img, pad_top=0, pad_bottom=0, pad_left=0, pad_right=0, **params):
        return cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                                  borderType=cv2.BORDER_CONSTANT, value=self.value)

    def apply_to_keypoints(self, keypoints, pad_top=0, pad_left=0, **params):
        keypoints = np.array(keypoints, dtype=np.float64, copy=True)
        if len(keypoints) == 0:
            return keypoints
        keypoints[:, 0] += pad_left
        keypoints[:, 1] += pad_top
        return keypoints

    def get_transform_init_args_names(self):
        return ("value", "pad_ratio")


class SaltAndPepperNoise(A.DualTransform):
    """Set up to `num_dots` random pixels to `value`."""

    def __init__(self, num_dots, value=(0, 0, 0), p=0.5):
        super().__init__(p=p)
        self.num_dots = num_dots
        self.value = value

    def apply(self, img, **params):
        img = img.copy()
        height, width = img.shape[:2]
        num_dots = random.randrange(self.num_dots + 1)
        for _ in range(num_dots):
            x = random.randrange(height)
            y = random.randrange(width)
            img[x, y] = self.value
        return img

    def apply_to_keypoints(self, keypoints, **params):
        return keypoints

    def get_transform_init_args_names(self):
        return ("value", "num_dots")
