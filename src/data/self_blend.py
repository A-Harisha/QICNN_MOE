"""Self-blended image (SBI) synthesis for generator-agnostic deepfake training.

Rationale
---------
Training on FF++ fakes teaches the network the *fingerprint of each generator*
in the training manifest. That transfers poorly: cross-dataset AUROC collapses
from ~0.98 in-domain to ~0.84 on Celeb-DF and ~0.70 on FaceShifter, because a
generator the model never saw leaves a different fingerprint.

Self-blending (Shiohara & Yamasaki, CVPR 2022; cf. Face X-ray, CVPR 2020)
sidesteps this. A pseudo-fake is manufactured from a *single real face* by
blending a photometrically/geometrically perturbed copy of that face back into
itself through a deformed mask. The only artefact the network can latch onto is
the **blending boundary**, which every face-swap pipeline must produce
regardless of how the inner face was generated. No generator is involved, so
nothing generator-specific can be memorised.

Deviation from the reference implementation
-------------------------------------------
The published method drives the blend mask from 68/81-point facial landmarks.
This repository's frames are already YuNet-aligned 224x224 crops, so the face
occupies a near-canonical position in every frame. We therefore sample an
irregular polygon around the canonical face region and deform it heavily
(elastic warp, erode/dilate, boundary blur) rather than running a landmark
detector inside the dataloader. This trades a little mask realism for roughly
two orders of magnitude less per-sample cost, which is what makes the recipe
usable on a single 8 GB GPU. The mask deformation is deliberately aggressive so
that the network cannot memorise one canonical boundary shape.
"""

from typing import Optional, Tuple

import albumentations as A
import cv2
import numpy as np


def _odd(value: int) -> int:
    value = int(value)
    return value + 1 if value % 2 == 0 else value


def _source_photometric(p: float = 1.0) -> A.Compose:
    """Colour/quality mismatch between the blended-in face and its surround.

    Real swaps rarely match the target's colour response exactly; this is the
    residual the detector should learn alongside the boundary itself.
    """
    try:
        compression = A.ImageCompression(quality_range=(40, 100), p=0.5)
    except TypeError:  # albumentations < 2.0 argument names
        compression = A.ImageCompression(quality_lower=40, quality_upper=100, p=0.5)
    return A.Compose(
        [
            # Kept modest on purpose: a violent colour shift is trivially
            # separable and would dominate the boundary cue we actually want.
            A.RGBShift(r_shift_limit=14, g_shift_limit=14, b_shift_limit=14, p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=7, sat_shift_limit=18, val_shift_limit=15, p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.5
            ),
            A.Sharpen(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.Downscale(
                scale_range=(0.6, 0.95),
                interpolation_pair={
                    "downscale": cv2.INTER_AREA,
                    "upscale": cv2.INTER_LINEAR,
                },
                p=0.3,
            ),
            compression,
        ],
        p=p,
    )


class SelfBlender:
    """Turn one real aligned face into a pseudo-fake with a blending boundary."""

    def __init__(
        self,
        mask_blur_range: Tuple[int, int] = (5, 31),
        mask_alpha_range: Tuple[float, float] = (0.55, 1.0),
        translate_px: float = 7.0,
        scale_range: Tuple[float, float] = (0.94, 1.06),
        rotate_deg: float = 4.0,
        elastic_alpha: float = 14.0,
        vertices: int = 24,
    ):
        self.mask_blur_range = mask_blur_range
        self.mask_alpha_range = mask_alpha_range
        self.translate_px = translate_px
        self.scale_range = scale_range
        self.rotate_deg = rotate_deg
        self.elastic_alpha = elastic_alpha
        self.vertices = vertices
        self._photometric = _source_photometric()

    # ---------------------------------------------------------------- mask --
    def _polygon_mask(self, height: int, width: int, rng: np.random.Generator) -> np.ndarray:
        # Tuned against the YuNet alignment used by the preprocessor: the inner
        # face spans roughly x in [0.28, 0.72] and y in [0.25, 0.85] of the crop.
        # A larger region would spill into hair/background, which no real swap
        # touches, and would teach a cue that does not exist at test time.
        centre_x = width * rng.uniform(0.47, 0.53)
        centre_y = height * rng.uniform(0.50, 0.60)
        axis_x = width * rng.uniform(0.20, 0.28)
        axis_y = height * rng.uniform(0.26, 0.36)

        angles = np.linspace(0.0, 2.0 * np.pi, self.vertices, endpoint=False)
        # Correlated radial noise keeps the outline face-like instead of spiky.
        noise = rng.normal(0.0, 1.0, self.vertices)
        noise = np.convolve(np.r_[noise[-3:], noise, noise[:3]], np.ones(3) / 3.0, "same")[
            3:-3
        ]
        radius = np.clip(1.0 + 0.10 * noise, 0.74, 1.26)

        xs = centre_x + axis_x * radius * np.cos(angles)
        ys = centre_y + axis_y * radius * np.sin(angles)
        points = np.stack([xs, ys], axis=1).astype(np.int32)

        mask = np.zeros((height, width), dtype=np.float32)
        cv2.fillPoly(mask, [points], 1.0)
        return mask

    def _elastic(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = mask.shape
        coarse = (6, 6)
        displacement_x = cv2.resize(
            rng.uniform(-1.0, 1.0, coarse).astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_CUBIC,
        )
        displacement_y = cv2.resize(
            rng.uniform(-1.0, 1.0, coarse).astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_CUBIC,
        )
        sigma = max(width, height) * 0.05
        displacement_x = cv2.GaussianBlur(displacement_x, (0, 0), sigma) * self.elastic_alpha
        displacement_y = cv2.GaussianBlur(displacement_y, (0, 0), sigma) * self.elastic_alpha

        grid_x = np.arange(width, dtype=np.float32)[None, :] + displacement_x
        grid_y = np.arange(height, dtype=np.float32)[:, None] + displacement_y
        return cv2.remap(
            mask,
            grid_x,
            grid_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    def build_mask(self, height: int, width: int, rng: np.random.Generator) -> np.ndarray:
        mask = self._polygon_mask(height, width, rng)
        mask = self._elastic(mask, rng)

        morph = rng.integers(-1, 2)
        if morph != 0:
            size = _odd(rng.integers(3, 11))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            mask = cv2.dilate(mask, kernel) if morph > 0 else cv2.erode(mask, kernel)

        # The boundary softness is the single most important nuisance factor:
        # a fixed blur width would let the network memorise one profile.
        blur = _odd(rng.integers(self.mask_blur_range[0], self.mask_blur_range[1] + 1))
        mask = cv2.GaussianBlur(mask, (blur, blur), 0)
        mask *= rng.uniform(*self.mask_alpha_range)
        return np.clip(mask, 0.0, 1.0)

    # ------------------------------------------------------------- geometry --
    def _warp(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape[:2]
        angle = rng.uniform(-self.rotate_deg, self.rotate_deg)
        scale = rng.uniform(*self.scale_range)
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
        matrix[0, 2] += rng.uniform(-self.translate_px, self.translate_px)
        matrix[1, 2] += rng.uniform(-self.translate_px, self.translate_px)
        return cv2.warpAffine(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    # ---------------------------------------------------------------- blend --
    def __call__(
        self, image: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Blend ``image`` into itself. Input/output are uint8 RGB."""
        if rng is None:
            rng = np.random.default_rng()
        height, width = image.shape[:2]

        # The perturbed copy always goes *inside* the mask. Perturbing the
        # surround instead would recolour the whole background, which is a far
        # louder cue than the blend boundary and one that no real manipulation
        # produces -- the network would learn it and then find nothing to use at
        # test time. Directional bias is handled by the photometric ops being
        # symmetric about zero, not by swapping the two sides.
        source = self._warp(image, rng)
        source = self._photometric(image=source)["image"]
        target = image

        mask = self.build_mask(height, width, rng)[..., None]
        blended = source.astype(np.float32) * mask + target.astype(np.float32) * (1.0 - mask)
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)
