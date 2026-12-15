"""Keep DexJoCo raw-action and HandChord residual experiments comparable."""

from pathlib import Path
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


FINETUNE = Path(__file__).resolve().parents[1] / "cfg" / "dexjoco" / "finetune"
TRAINING_TASKS = ("fold_glasses", "pick_bucket", "pinch_tongs", "water_plant")


class ResidualConfigTests(unittest.TestCase):
    def test_distill_and_hand_chord_share_experiment_settings(self):
        for task in TRAINING_TASKS:
            with self.subTest(task=task), initialize_config_dir(
                config_dir=str(FINETUNE / task), version_base=None
            ):
                distill = compose(config_name="ft_distill_residual_flow_unet_img")
                chord = compose(config_name="ft_hand_chord_residual_flow_unet_img")
                raw = OmegaConf.to_container(distill, resolve=True, throw_on_missing=True)
                latent = OmegaConf.to_container(chord, resolve=True, throw_on_missing=True)

                # Run identifiers and the residual representation are variant-specific.
                for cfg in (raw, latent):
                    del cfg["name"], cfg["logdir"], cfg["wandb"]["run"]
                    del cfg["model"]["_target_"]
                del latent["model"]["chord_path"]
                self.assertEqual(raw, latent)

    def test_training_defaults(self):
        for task in TRAINING_TASKS:
            with self.subTest(task=task), initialize_config_dir(
                config_dir=str(FINETUNE / task), version_base=None
            ):
                cfg = compose(config_name="ft_distill_residual_flow_unet_img")
                is_pinch = task == "pinch_tongs"
                checkpoint = Path(cfg.base_policy_path)
                self.assertEqual(checkpoint.parts[-4:], (task, "bc", "checkpoint", "state_2000.pt"))
                self.assertEqual(cfg.model.pretrained_flow_policy_path, cfg.base_policy_path)
                self.assertEqual(cfg.model.bc_loss_weight, 100.0 if is_pinch else 50.0)
                self.assertEqual(
                    cfg.model.q_underestimation_threshold,
                    -0.5 if is_pinch else -0.25,
                )
                self.assertEqual((cfg.num_eval_episodes, cfg.eval_n_envs), (25, 4))
                self.assertEqual(cfg.train.num_train_steps, 30000)
                self.assertEqual(cfg.train.log_freq, 10)
                save_freq = 1200 if is_pinch else 1000
                self.assertEqual(cfg.train.save_freq, save_freq)
                self.assertEqual(cfg.train.eval_freq, 500 if task == "water_plant" else save_freq)
                self.assertEqual(cfg.train.buffer_warmup_transitions, 0)
                self.assertEqual(cfg.train.critic_pretrain_steps, 0)
                self.assertEqual(cfg.train.lr_scheduler.first_cycle_steps, 2000 if is_pinch else 1000)
                self.assertEqual(cfg.train.lr_scheduler.warmup_steps, 20 if is_pinch else 10)
