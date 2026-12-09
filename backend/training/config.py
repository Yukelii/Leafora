"""Training configuration. Mirrors `tomato-leaf-disease-94-accuracy.ipynb`.

Every value below is traceable to the notebook; where the notebook hard-coded
something we now derive it, and we say so.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Repo root (this file lives in backend/training/).
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]

# --- dataset ---------------------------------------------------------------
#: Notebook used `/kaggle/input/tomatoleaf/tomato/train` and `.../val`.
#: This project's copy is `<repo>/tomato/train` and `<repo>/tomato/val`.
DATASET_DIR = Path(os.getenv("DATASET_DIR", REPO_ROOT / "tomato"))
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"

# --- training hyperparameters (from the notebook) --------------------------
IMAGE_SIZE = 256
#: 32 is the notebook's value. The override exists for one reason: fine-tuning with
#: a deeper unfreeze (conv4_block1 instead of conv5_block1) roughly doubles video
#: memory, and BATCH_SIZE=16 is the escape hatch when a free GPU runs out.
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
LEARNING_RATE = 1e-4
MAX_EPOCHS = 100  # notebook: model.fit(..., epochs=100)
#: Notebook: EarlyStopping(patience=0) -> stop on the first epoch without
#: improvement in validation loss, and the notebook does NOT set
#: restore_best_weights, so the final weights are the last epoch's.
EARLY_STOPPING_PATIENCE = 0
MONITOR = "val_loss"
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "1337"))  # numpy seed used by cnn_train.py

# --- outputs ---------------------------------------------------------------
CHECKPOINT_DIR = BACKEND_ROOT / "training" / "checkpoints"
EXPORT_DIR = BACKEND_ROOT / "models" / "exported"
RESULTS_DIR = BACKEND_ROOT / "training" / "results"

#: Name of the exported Keras model from stage 1 (lab data).
#: `MODEL_PATH` in the API points here until stage 2 is measured.
EXPORTED_MODEL_NAME = "leafora_densenet121.keras"
EXPORTED_MODEL_PATH = EXPORT_DIR / EXPORTED_MODEL_NAME

#: The field fine-tune (stage 2). This is what the API serves whenever it exists,
#: so it is also the model a field score must be quoted from.
FIELD_MODEL_NAME = "leafora_densenet121_field.keras"
FIELD_MODEL_PATH = EXPORT_DIR / FIELD_MODEL_NAME

#: One rule, mirroring `app/config.py::_default_model_path`: the field model when it
#: is present, otherwise the lab model. Scoring scripts default here so they can
#: never report on one model while the app serves another.
SERVED_MODEL_PATH = FIELD_MODEL_PATH if FIELD_MODEL_PATH.is_file() else EXPORTED_MODEL_PATH

#: Where the API reads the trained class order from.
CLASS_NAMES_PATH = BACKEND_ROOT / "app" / "ml" / "class_names.json"

# --- field data (real photos) ---------------------------------------------
#: Lab-vs-field gap work. The lab model is measured on this set, then fine-tuned on
#: its train split and re-measured on its val split.
#: Layout matches the lab set: <dir>/train/<class>/ and <dir>/val/<class>/.
FIELD_DATASET_DIR = Path(os.getenv("FIELD_DATASET_DIR", REPO_ROOT / "datasets" / "tomato_field"))
FIELD_TRAIN_DIR = FIELD_DATASET_DIR / "train"
FIELD_VAL_DIR = FIELD_DATASET_DIR / "val"
#: The only folder a quoted field score may come from. `val` does three jobs -
#: early stopping watches it, the threshold sweep tunes on it, and a score quoted
#: from it is therefore optimistic. This folder is carved out of `train` once by
#: `training/split_field_test.py`, then never trained on and never watched.
FIELD_TEST_DIR = FIELD_DATASET_DIR / "test"

# --- fine-tuning (stage 2, NOT part of the notebook) -----------------------
#: Stage 2 is an addition, not the notebook's configuration. The base stage stays
#: byte-for-byte the notebook's: frozen DenseNet121, Adam 1e-4.
#: Stage 2 unfreezes the top of DenseNet and learns slowly so the field photos
#: adjust the features without erasing what the lab images taught.
FINETUNE_LEARNING_RATE = float(os.getenv("FINETUNE_LEARNING_RATE", "1e-5"))
#: 15 epochs was not enough: the measured run improved val_loss on every single
#: epoch right up to the cap, so it was cut off mid-learning. 25 gives it room to
#: converge while still fitting in a free Colab session; early stopping ends it
#: sooner when field val_loss stops improving.
FINETUNE_EPOCHS = int(os.getenv("FINETUNE_EPOCHS", "25"))
#: Here patience > 0 on purpose: the field set is small, so a couple of noisy
#: epochs must not end the run. This differs from the notebook and is documented
#: as a deviation.
FINETUNE_PATIENCE = int(os.getenv("FINETUNE_PATIENCE", "8"))
#: Last DenseNet block to unfreeze (everything from here on becomes trainable).
#: conv5_block1 unfreezes the whole last block, not just its tail, because the
#: tail alone could not close the lab-to-field gap.
FINETUNE_UNFREEZE_FROM = os.getenv("FINETUNE_UNFREEZE_FROM", "conv5_block1")
#: Share of the training batches that come from real (field) photos; the rest come
#: from lab photos. `mix_datasets` used to yield one of each whatever this said,
#: while the docstring claimed 25% - so the ratio is now honoured and recorded.
#: 1.0 turns the lab photos off entirely (not recommended: it loses what stage 1 learned).
FINETUNE_FIELD_SHARE = float(os.getenv("FINETUNE_FIELD_SHARE", "0.5"))

#: Share of field/train used for fine-tuning. 1.0 = use all of it.
#: field/val is a separate folder and stays unseen either way, so using all of
#: field/train is still an honest measurement - and 25% was throwing away most of
#: the real photos we have.
FINETUNE_FIELD_SAMPLE = float(os.getenv("FINETUNE_FIELD_SAMPLE", "1.0"))

# --- image variation (stage 2, NOT part of the notebook) -------------------
#: The notebook trains on jitter-free images, which is why stage 1 holds up on
#: lab photos and not on real ones. Stage 2 varies the TRAINING batches only:
#: rotate, zoom, shift, brightness, contrast and colour. Validation photos are
#: left untouched, so the field accuracy stays an honest number.
#: 0 turns the variation off again (an escape hatch, not the intended setting).
AUGMENT_ENABLED = os.getenv("AUGMENT_ENABLED", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
#: Multiplies every strength in `training/augmentation.py::DEFAULT_STRENGTH`.
AUGMENT_SCALE = float(os.getenv("AUGMENT_SCALE", "1.0"))

#: The stage-2 model is exported under its own name so the lab model is never lost.
FINETUNED_MODEL_NAME = "leafora_densenet121_field.keras"
FINETUNED_MODEL_PATH = EXPORT_DIR / FINETUNED_MODEL_NAME
#: Every fine-tune that cannot beat its starting model lands here instead of
#: replacing `FINETUNED_MODEL_PATH`. The app loads the shipped name, so a worse
#: run can no longer take over the model that actually scores better.
FINETUNE_CANDIDATE_PATH = EXPORT_DIR / "candidates" / "leafora_densenet121_field_candidate.keras"

# --- joint training (Plan 2: one model, trained from ImageNet on both photo sets) --
#: This run replaces the two-stage design. Stage 1 (lab only) and stage 2 (fine-tune)
#: are kept for the record, but neither produced a number that can be quoted: both
#: models were written before `field/test` was carved out, so both had already seen
#: those photos. A model trained from ImageNet weights has seen none of them, which
#: is what makes its test score honest for the first time.
#: The head-only warm-up cannot collapse (nothing below the head moves), which is
#: the failure mode that ended the last two fine-tunes.
JOINT_EPOCHS = int(os.getenv("JOINT_EPOCHS", "12"))
JOINT_WARMUP_EPOCHS = int(os.getenv("JOINT_WARMUP_EPOCHS", "4"))
JOINT_HEAD_LEARNING_RATE = float(os.getenv("JOINT_HEAD_LEARNING_RATE", "1e-3"))
JOINT_LEARNING_RATE = float(os.getenv("JOINT_LEARNING_RATE", "2e-5"))
#: Half lab, half field. The lab photos keep the crisp symptom shapes; the field
#: photos teach backgrounds, angles and light. 1.0 would turn the lab photos off.
JOINT_FIELD_SHARE = float(os.getenv("JOINT_FIELD_SHARE", "0.5"))
JOINT_UNFREEZE_FROM = os.getenv("JOINT_UNFREEZE_FROM", "conv4_block1")
JOINT_PATIENCE = int(os.getenv("JOINT_PATIENCE", "4"))
#: Softens one-hot targets so a confused class keeps usable probabilities. The
#: 2026-12-09 run reached 73% accuracy with a loss of 0.76: it was confidently
#: wrong on Early blight (34% recall), Leaf Mold (52%) and Target Spot (56%).
#: 0 turns it off; 0.1 is the usual starting point.
JOINT_LABEL_SMOOTHING = float(os.getenv("JOINT_LABEL_SMOOTHING", "0.1"))
#: The new model is written under its own name. Nothing here overwrites the model
#: the app serves today - promotion is a separate, measured step
#: (`training/promote_joint.py`), so a bad run can never take over silently.
JOINT_MODEL_NAME = "leafora_densenet121_joint.keras"
JOINT_MODEL_PATH = EXPORT_DIR / JOINT_MODEL_NAME
JOINT_MODEL_VERSION = os.getenv("JOINT_MODEL_VERSION", "leafora-densenet121-joint-v1")
#: Full size of the model the app must be able to load, in bytes. Measured on the
#: exported DenseNet121 files: 29-32 MB. The ceiling is deliberately generous - it
#: exists to catch a run that saved something wildly bigger (a model that saved its
#: augmentation layers, or a much larger backbone), not to enforce a tight limit.
MODEL_MAX_BYTES = int(os.getenv("MODEL_MAX_BYTES", str(64 * 1024 * 1024)))

MODEL_VERSION = os.getenv("MODEL_VERSION", "leafora-densenet121-v1")
