import math
from pathlib import Path
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    name: str
    seed: int
    device: str
    plot: bool
    average: str


class DataConfig(BaseModel):
    name: str
    img_dir: Path
    gt_dir: Path
    img_suffix: Union[str, List[str]] = Field(
        default=".tif",
        description="Extension or suffix of the images (e.g. .tif, _flair.nii.gz)",
    )
    gt_suffix: Union[str, List[str]] = Field(
        default=".tif",
        description="Extension or suffix of the masks (e.g. .tif, _seg.nii.gz)",
    )
    img_size: int = Field(gt=0)
    patch_size: int = Field(gt=0)
    threshold: float = Field(gt=0.0, lt=1.0)
    remove_skull: Optional[bool] = None
    target_region: Literal["WT", "TC", "ET", "ALL"] = Field(
        default="WT",
        description="Target sub-region to segment: WT (Whole Tumor), TC (Tumor Core), or ET (Enhancing Tumor)",
    )
    n_images: Optional[int] = Field(default=None, gt=1)

    @model_validator(mode="after")
    def validate_fields(self):
        self._validate_path()
        self._validate_patch_size()
        return self

    def _validate_path(self):
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"{self.img_dir} does not exists.")
        if not self.gt_dir.is_dir():
            raise FileNotFoundError(f"{self.gt_dir} does not exists.")

    def _validate_patch_size(self):
        if self.img_size % self.patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")


class ModelConfig(BaseModel):
    name: str
    family: Literal["quantum", "classical", "hybrid"]
    num_classes: int = Field(gt=0)
    layers: int = Field(gt=0)
    n_qubits: Optional[int] = None


class LossConfig(BaseModel):
    name: str = Field(
        default="combined",
        description="Loss function to use: 'combined', 'dice', 'bce' or 'focal_tversky', 'dice_focal'",
    )
    dice_weight: Optional[float] = Field(default=0.5)
    focal_weight: Optional[float] = Field(default=0.5)
    alpha: Optional[float] = Field(default=0.7)
    beta: Optional[float] = Field(default=0.3)
    gamma: Optional[float] = Field(default=4.0 / 3.0)
    smooth: float = Field(
        default=1e-6, description="Smoothing factor for Dice components"
    )


class TrainConfig(BaseModel):
    epochs: int = Field(ge=0)
    lr: float = Field(gt=0.0, lt=1.0)
    batch_size: int = Field(default=1)
    verbose: int = Field(default=0)
    threshold: float = Field(gt=0.0, lt=1.0)
    test_size: float = Field(gt=0.0, lt=1.0)
    stride: int = Field(gt=0)
    grad_clip: float = Field(gt=0.0)
    loss: LossConfig = Field(default_factory=LossConfig)


class Config(BaseModel):
    project: ProjectConfig
    data: DataConfig
    model: ModelConfig
    train: TrainConfig

    @model_validator(mode="after")
    def compute_fields(self):
        self._compute_n_qubits()
        # self._set_remove_skull()
        return self

    def _compute_n_qubits(self):
        if self.model.family in {"quantum", "hybrid"} and self.model.n_qubits is None:
            self.model.n_qubits = math.ceil(2 * math.log2(self.data.patch_size))

    # def _set_remove_skull(self):
    #     if self.model.family == "quantum":
    #         self.data.remove_skull = True
