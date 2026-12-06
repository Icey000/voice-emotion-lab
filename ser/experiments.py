"""Second-round configurations in Slurm array order."""

SEEDS = (42, 43, 44)
CONFIGS = {
    # Architecture, temporal pooling, trainable parameters
    "S1": ("scratch", "mean", "full"),
    "S2": ("scratch", "masked", "full"),
    "S3": ("scratch_wide", "masked", "full"),
    "R1": ("resnet18", "masked", "head"),
    "R2": ("resnet18", "mean", "full"),
    "R3": ("resnet18", "masked", "full"),
    "P1": ("cnn14", "mean", "full"),
    "P2": ("cnn14", "masked", "full"),
}
CREMA_CONFIGS = ("S2", "P2")
