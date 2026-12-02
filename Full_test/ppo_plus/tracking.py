"""Weights & Biases setup shared by the experiment runners."""

import os


def setup_wandb(project, hyperparameters):
    """Initialize and return a W&B run for one experiment."""
    import wandb  # lazy: only needed if W&B logging is turned on

    return wandb.init(
        config=hyperparameters,
        project=project,
        mode=os.environ.get("WANDB_MODE", "online"),
        save_code=True,
    )
