import os
import datetime
import collections
import warnings

import numpy as np
import torch
import torch.nn.functional as F

import sklearn.exceptions
warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)

from models import ecgTransForm
from dataloader import data_generator
from configs.data_configs import get_dataset_class
from configs.hparams import get_hparams_class
from utils import AverageMeter, to_device, _save_metrics, copy_Files
from utils import fix_randomness, starting_logs, save_checkpoint, _calc_metrics, _plot_umap
from utils_loss import FocalLoss, CombinedLoss
from explainability import visualize_explanation
from dashboard_generator import generate_dashboard


class trainer(object):
    def __init__(self, args):
        # dataset parameters
        self.dataset = args.dataset
        self.seed_id = args.seed_id

       # ============================
        # DEVICE SETUP
        # ============================

        # allow forcing a specific GPU index via args.gpu_id (optional)
        if hasattr(args, "gpu_id") and args.gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

        # pick cuda if available else cpu
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ----- PRINT CLEAR MESSAGE ABOUT CPU OR GPU -----
        if self.device.type == "cuda":
            print("\n[GPU] Training will run on **GPU: CUDA**")
            try:
                print(f"CUDA Device 0 Name: {torch.cuda.get_device_name(0)}")
                print(f"Total CUDA Devices Available: {torch.cuda.device_count()}\n")
            except Exception:
                pass
        else:
            print("\n[CPU] CUDA not available. Training will run on **CPU**.\n")

        # Optional flags in args
        self.use_amp = getattr(args, "use_amp", False)  # mixed precision
        self.use_dataparallel = getattr(args, "use_dataparallel", False)
        self.use_tta = getattr(args, "use_tta", False)
        self.ensemble_seeds = getattr(args, "ensemble_seeds", [])
        self.transfer_from = getattr(args, "transfer_from", None)

        # cudnn optimizations if using CUDA
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True


        # print device info for debug
        print(f"Using device: {self.device}")
        if self.device.type == "cuda":
            try:
                print("CUDA device name:", torch.cuda.get_device_name(0))
                print("CUDA available, devices:", torch.cuda.device_count())
                # memory summary can be verbose; uncomment if needed for debugging
                # print(torch.cuda.memory_summary())
            except Exception:
                pass

        # Exp Description
        # Exp Description
        if getattr(args, "eval_only", False):
            self.run_description = args.run_description
        elif getattr(args, "resume", False):
            self.run_description = args.run_description
            print(f"Resume Mode: Reusing existing folder {self.run_description}")
        else:
            self.run_description = f"{args.run_description}_{datetime.datetime.now().strftime('%H_%M')}"
        self.experiment_description = args.experiment_description

        # paths
        self.home_path = os.getcwd()
        self.save_dir = os.path.join(os.getcwd(), "experiments_logs")
        self.exp_log_dir = os.path.join(self.save_dir, self.experiment_description, self.run_description)
        os.makedirs(self.exp_log_dir, exist_ok=True)

        self.data_path = args.data_path

        # Specify runs
        self.num_runs = args.num_runs

        # get dataset and base model configs
        self.dataset_configs, self.hparams_class = self.get_configs()

        # Specify hparams
        self.hparams = self.hparams_class.train_params
        
        if hasattr(args, "num_epochs") and args.num_epochs is not None:
            self.hparams["num_epochs"] = args.num_epochs

        # Placeholder for optimizer and loss; created in train()
        self.optimizer = None
        self.cross_entropy = None

    def get_configs(self):
        dataset_class = get_dataset_class(self.dataset)
        hparams_class = get_hparams_class("supervised")
        return dataset_class(), hparams_class()

    def load_data(self, data_type):
        # NOTE: data_generator should return DataLoaders (train_dl, val_dl, test_dl)
        # For best host->GPU transfers, ensure the DataLoader created inside data_generator uses:
        # pin_memory=(self.device.type == "cuda") and a sensible num_workers (>0)
        self.train_dl, self.val_dl, self.test_dl, self.cw_dict = \
            data_generator(self.data_path, data_type, self.hparams)

    def calc_results_per_run(self):
        acc, f1 = _calc_metrics(self.pred_labels, self.true_labels, self.dataset_configs.class_names)
        return acc, f1

    def train(self):
        copy_Files(self.exp_log_dir)  # save a copy of training files

        self.metrics = {'accuracy': [], 'f1_score': []}

        # fixing random seed
        fix_randomness(int(self.seed_id))

        # Logging
        self.logger, self.scenario_log_dir = starting_logs(self.dataset, self.exp_log_dir, self.seed_id)
        self.logger.debug(self.hparams)

        # Load data
        self.load_data(self.dataset)

        # Create model and move to device
        model = ecgTransForm(configs=self.dataset_configs, hparams=self.hparams)
        
        model.to(self.device)

        # Create optimizer early (needed for state dict loading)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.hparams["learning_rate"],
            weight_decay=self.hparams["weight_decay"],
            betas=(0.9, 0.99)
        )

        # Scheduler early (needed for state dict loading)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.hparams["num_epochs"], eta_min=1e-5)

        # Variables for resumption
        start_epoch = 1
        best_acc = 0
        best_f1 = 0
        counter = 0

        # --- RESUMPTION LOGIC (Prioritize checkpoint_last.pt in exp_log_dir) ---
        checkpoint_last_path = os.path.join(self.exp_log_dir, "checkpoint_last.pt")
        
        # 1. Try resuming from local 'checkpoint_last.pt' (Full Resume)
        if os.path.exists(checkpoint_last_path):
            print(f"RESUMING from {checkpoint_last_path}...")
            checkpoint = torch.load(checkpoint_last_path, map_location=self.device)
            
            # Load Model
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint["model"].items() if k in model_dict}
            model.load_state_dict(pretrained_dict)
            
            # Load Optimizer
            if "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"]:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            
            # Load Scheduler
            if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"]:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            # Restore Epoch
            if "epoch" in checkpoint:
                start_epoch = checkpoint["epoch"] + 1
                print(f"  -> Resuming at Epoch {start_epoch}")
            
            print("  -> Full state restored (Model, Optimizer, Scheduler, Epoch)")

        # 2. Else try transfer_from (Weights Only or Best Checkpoint)
        elif self.transfer_from and os.path.exists(self.transfer_from):
            print(f"TRANSFER LEARNING from {self.transfer_from}...")
            checkpoint = torch.load(self.transfer_from, map_location=self.device)
            pretrained_dict = checkpoint["model"]
            model_dict = model.state_dict()
            
            # Filter out classifier layer (clf) if sizes mismatch (standard transfer logic)
            # But if we are resuming the same experiment, we might want strict loading.
            # Assuming 'transfer_from' implies potential architecture match or transfer:
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            
            # Safe update
            model_dict.update(pretrained_dict) 
            model.load_state_dict(model_dict)
            print("  -> Weights loaded successfully.")
            
            # Fallback: If transfer_from is actually a checkpoint_last/best from same exp, try loading epoch?
            # For now, sticking to request: transfer_from = weights only usually, unless it's a resume script.
            if "epoch" in checkpoint and "optimizer_state_dict" in checkpoint:
                 # Heuristic: if it has opt state, it might be a resume attempt
                 pass 
        else:
            print("Starting Fresh Training.")

        # Optionally wrap model for multi-gpu (simple DP)
        if self.use_dataparallel and self.device.type == "cuda" and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
            self.logger.debug(f"Using DataParallel on {torch.cuda.device_count()} GPUs")


        # Optimizer created early

        # class weights -> tensor on device
        if hasattr(self.dataset_configs, 'class_weights'):
            print(f"Using manual class weights: {self.dataset_configs.class_weights}")
            weights_tensor = torch.tensor(self.dataset_configs.class_weights).float().to(self.device)
        else:
            weights = [float(value) for value in self.cw_dict.values()]
            weights_array = np.array(weights).astype(np.float32)
            weights_tensor = torch.tensor(weights_array).to(self.device)
        
        # Use CombinedLoss (Focal + Dice) for F1 optimization
        self.cross_entropy = CombinedLoss(
            focal_weight=0.5,  # Balanced weights
            dice_weight=0.5,   # Equal focus on F1
            gamma=2, 
            class_weights=weights_tensor
        )

        # Scheduler loaded early

        # Optional AMP scaler if using mixed precision
        scaler = torch.cuda.amp.GradScaler() if (self.use_amp and self.device.type == "cuda") else None
        
        # Load Scaler state if resuming
        if scaler is not None and "checkpoint" in locals() and "scaler_state_dict" in checkpoint:
            print("  -> Loading GradScaler state...")
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        if scaler is not None:
            self.logger.debug("Using AMP (torch.cuda.amp) for mixed precision training")

        best_acc = 0 # reset if not resumed (or track validation history if needed, but 0 is safe for now)
        # If resuming, we might want to load best_f1 from somewhere, but usually file-check is enough.
        
        patience = 999  # Disabled early stopping for maximum epoch training
        # counter = 0 (Defined above)

        # Average meters
        loss_avg_meters = collections.defaultdict(lambda: AverageMeter())

        # training..
        for epoch in range(start_epoch, self.hparams["num_epochs"] + 1):
            print(f"=== Epoch {epoch}/{self.hparams['num_epochs']} ===")
            model.train()

            for step, batches in enumerate(self.train_dl):
                batches = to_device(batches, self.device)

                data = batches['samples'].float()
                labels = batches['labels'].long()

                # ====== Source =====================
                self.optimizer.zero_grad()
                
                # forward with or without autocast (AMP)
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        logits = model(data)
                        x_ent_loss = self.cross_entropy(logits, labels)
                    scaler.scale(x_ent_loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    logits = model(data)
                    x_ent_loss = self.cross_entropy(logits, labels)
                    x_ent_loss.backward()
                    self.optimizer.step()
                
                losses = {'Total_loss': x_ent_loss.item()}
                for key, val in losses.items():
                    loss_avg_meters[key].update(val, self.hparams["batch_size"])
            
            # Step the scheduler
            self.scheduler.step()

            # evaluate on validation set (only every N epochs to save time)
            val_interval = 1 # Keep 1 for now to ensure best_f1 is updated, but could be 2 if needed
            if epoch % val_interval == 0 or epoch == self.hparams["num_epochs"]:
                self.evaluate(model, self.val_dl)
            tr_acc, tr_f1 = self.calc_results_per_run()
            # logging
            self.logger.debug(f'[Epoch : {epoch}/{self.hparams["num_epochs"]}]')
            for key, val in loss_avg_meters.items():
                self.logger.debug(f'{key}\t: {val.avg:2.4f}')
            self.logger.debug(f'TRAIN: Acc:{tr_acc:2.4f} \t F1:{tr_f1:2.4f}')

            # VALIDATION part (second pass; you had evaluate twice originally - keeping that behavior)
            self.evaluate(model, self.val_dl)
            ts_acc, ts_f1 = self.calc_results_per_run()
            
            if ts_f1 > best_f1:  # save best model based on best f1.
                best_f1 = ts_f1
                best_acc = ts_acc
                counter = 0  # Reset patience counter
                # unwrap model if DataParallel when saving to get original module's state_dict
                model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
                save_checkpoint(self.exp_log_dir, model_to_save, self.dataset, self.dataset_configs, self.hparams, "best")
                _save_metrics(self.pred_labels, self.true_labels, self.exp_log_dir, "validation_best")
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break

            # logging
            self.logger.debug(f'VAL  : Acc:{ts_acc:2.4f} \t F1:{ts_f1:2.4f} (best: {best_f1:2.4f})')
            self.logger.debug(f'-------------------------------------')
            
            # --- SAVE LATEST CHECKPOINT (Robust Recovery) ---
            print(f"Saving checkpoint_last.pt (Epoch {epoch})...")
            # unwrap model if DataParallel
            model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
            
            save_dict = {
                "epoch": epoch,
                "model": model_to_save.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "best_f1": best_f1,
                "best_acc": best_acc,
                # Compatibility with existing util
                "dataset": self.dataset,
                "configs": self.dataset_configs.__dict__,
                "hparams": dict(self.hparams)
            }
            torch.save(save_dict, os.path.join(self.exp_log_dir, "checkpoint_last.pt"))

        # After training loop: save last metrics/state
        _save_metrics(self.pred_labels, self.true_labels, self.exp_log_dir, "validation_last")
        self.logger.debug("LAST EPOCH PERFORMANCE on validation set...")
        self.logger.debug(f'Acc:{ts_acc:2.4f} \t F1:{ts_f1:2.4f}')

        self.logger.debug(":::::::::::::")
        # BEST EPOCH
        self.logger.debug("BEST EPOCH PERFORMANCE on validation set ...")
        self.logger.debug(f'Acc:{best_acc:2.4f} \t F1:{best_f1:2.4f}')

        # Logic moved into loop for safety, but final save ensures consistency
        # model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
        # save_checkpoint(self.exp_log_dir, model_to_save, self.dataset, self.dataset_configs, self.hparams, "last")


        # TESTING
        print(" === Evaluating on TEST set ===")
        # TESTING
        print(" === Evaluating on TEST set ===")
        if self.use_tta:
            print("Using Test Time Augmentation (TTA)...")
            self.evaluate_with_tta(model, self.test_dl)
        else:
            self.evaluate(model, self.test_dl)
        test_acc, test_f1 = self.calc_results_per_run()
        _save_metrics(self.pred_labels, self.true_labels, self.exp_log_dir, "test_last")
        self.logger.debug(f'Acc:{test_acc:2.4f} \t F1:{test_f1:2.4f}')
        
        # Generate UMAP visualization plot using the best model
        print("\n === Generating UMAP visualization plot ===")
        try:
            # Load the best model for visualization
            best_model_path = os.path.join(self.exp_log_dir, "checkpoint_best.pt")
            if os.path.exists(best_model_path):
                checkpoint = torch.load(best_model_path, map_location=self.device)
                viz_model = ecgTransForm(configs=self.dataset_configs, hparams=self.hparams)
                viz_model.load_state_dict(checkpoint["model"])
                viz_model.to(self.device)
                viz_model.eval()
            else:
                print("Warning: Best model checkpoint not found. Using current model for visualization.")
                # Unwrap model if DataParallel
                viz_model = model.module if isinstance(model, torch.nn.DataParallel) else model
                viz_model.eval()
            
            # Get class names from dataset configs
            class_names = self.dataset_configs.class_names
            
            # Generate UMAP plot
            _plot_umap(viz_model, self.test_dl, self.device, self.scenario_log_dir, class_names)
            self.logger.debug(f"UMAP plot generated and saved in {self.scenario_log_dir}/umap_plots/")
        except Exception as e:
            print(f"Warning: Could not generate UMAP plot: {e}")
            print("This is not critical - training completed successfully.")
            import traceback
            traceback.print_exc()

        # Generate Explainability (Grad-CAM)
        print("\n === Generating Explainability Visualizations (Grad-CAM) ===")
        try:
            # Re-load (or use existing viz_model)
            viz_save_dir = os.path.join(self.scenario_log_dir, "explanations")
            # Reuse viz_model from UMAP step if available, else load
            if 'viz_model' not in locals():
                 # Should ensure viz_model is loaded
                 pass # Use model from previous block or reload
            
            # Simple reload to be safe and clean
            best_model_path = os.path.join(self.exp_log_dir, "checkpoint_best.pt")
            if os.path.exists(best_model_path):
                 checkpoint = torch.load(best_model_path, map_location=self.device)
                 expl_model = ecgTransForm(configs=self.dataset_configs, hparams=self.hparams)
                 expl_model.load_state_dict(checkpoint["model"])
                 expl_model.to(self.device)
                 visualize_explanation(expl_model, self.test_dl, self.device, viz_save_dir, num_samples=5)
                 print(f"Explanations saved to {viz_save_dir}")
            else:
                 print("Best model not found for explanations.")

        except Exception as e:
             print(f"Warning: Could not generate explanations: {e}")
             import traceback
             traceback.print_exc()
        
        try:
            generate_dashboard(self.exp_log_dir)
        except Exception as e:
            print(f"Could not generate dashboard: {e}")

    def evaluate_with_tta(self, model, dataset):
        model.to(self.device).eval()
        self.pred_labels = np.array([])
        self.true_labels = np.array([])

        with torch.no_grad():
            for batches in dataset:
                batches = to_device(batches, self.device)
                data = batches['samples'].float()
                labels = batches['labels'].long()

                # Original
                logits = model(data)
                probs = F.softmax(logits, dim=1)

                # Augmentation 1: Noise
                noise = torch.randn_like(data) * 0.05
                logits_noise = model(data + noise)
                probs += F.softmax(logits_noise, dim=1)

                # Augmentation 2: Scale (0.9)
                logits_scale1 = model(data * 0.9)
                probs += F.softmax(logits_scale1, dim=1)

                # Augmentation 3: Scale (1.1)
                logits_scale2 = model(data * 1.1)
                probs += F.softmax(logits_scale2, dim=1)

                # Average
                probs /= 4.0
                pred = probs.argmax(dim=1)

                self.pred_labels = np.append(self.pred_labels, pred.cpu().numpy())
                self.true_labels = np.append(self.true_labels, labels.data.cpu().numpy())
        
        return 0.0

    def evaluate(self, model, dataset):
        # ensure model on correct device and set eval
        model.to(self.device).eval()

        total_loss_ = []

        self.pred_labels = np.array([])
        self.true_labels = np.array([])

        with torch.no_grad():
            for batches in dataset:
                batches = to_device(batches, self.device)
                data = batches['samples'].float()
                labels = batches['labels'].long()

                # forward pass
                # If model is wrapped in DataParallel, it still works the same
                predictions = model(data)

                # compute loss (note: CrossEntropyLoss used during training uses class weights; here we compute scalar loss)
                loss = F.cross_entropy(predictions, labels)
                total_loss_.append(loss.item())
                pred = predictions.detach().argmax(dim=1)  # get the index of the max log-probability

                # move predictions and labels to cpu for metric computation/storage
                self.pred_labels = np.append(self.pred_labels, pred.cpu().numpy())
                self.true_labels = np.append(self.true_labels, labels.data.cpu().numpy())

        # average loss across batches
        # protect against empty list (shouldn't happen if dataset not empty)
        if len(total_loss_) > 0:
            self.trg_loss = torch.tensor(total_loss_).mean()
        else:
            self.trg_loss = torch.tensor(0.0)

        # optional: return loss for quick debugging if caller expects it
        return self.trg_loss.item()

    def test(self):
        # Load data
        self.load_data(self.dataset)

        # Create model
        model = ecgTransForm(configs=self.dataset_configs, hparams=self.hparams)
        model.to(self.device)

        # Load best checkpoint
        best_model_path = os.path.join(self.exp_log_dir, "checkpoint_best.pt")
        if os.path.exists(best_model_path):
            print(f"Loading best model from {best_model_path}")
            checkpoint = torch.load(best_model_path, map_location=self.device)
            model.load_state_dict(checkpoint["model"])
        else:
            print(f"Warning: Best model checkpoint not found at {best_model_path}. Testing with random weights.")

        # Evaluate
        print(" === Evaluating on TEST set ===")
        if self.use_tta:
            print("Using Test Time Augmentation (TTA)...")
            self.evaluate_with_tta(model, self.test_dl)
        else:
            self.evaluate(model, self.test_dl)
        
        test_acc, test_f1 = self.calc_results_per_run()
        print(f'Test Results - Acc: {test_acc:.4f}, F1: {test_f1:.4f}')
        return test_acc, test_f1

    def evaluate_ensemble(self, seeds):
        self.load_data(self.dataset)
        self.pred_labels = np.array([])
        self.true_labels = np.array([])
        
        # Prepare models
        models = []
        for seed in seeds:
            # Simplified logic: Look in the current experiment directory for _seed_X folder
            checkpoint_path = os.path.join(self.exp_log_dir, f"_seed_{seed}", "checkpoint_best.pt")
            
            if os.path.exists(checkpoint_path):
                print(f"Loading model for seed {seed} from {checkpoint_path}")
                model = ecgTransForm(configs=self.dataset_configs, hparams=self.hparams)
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                model.load_state_dict(checkpoint["model"])
                model.to(self.device)
                model.eval()
                models.append(model)
            else:
                print(f"Error: Checkpoint not found at {checkpoint_path}")

        if not models:
            print("No models loaded for ensemble.")
            return

        print(f"Ensembling {len(models)} models with weights...")
        # Weights: Give more weight to Seed 0 (Model 0) as it is better (98.70% vs 98.67%)
        # If 2 models: 0.6, 0.4
        weights = [0.6, 0.4] if len(models) == 2 else [1.0/len(models)] * len(models)
        
        with torch.no_grad():
            for batches in self.test_dl:
                batches = to_device(batches, self.device)
                data = batches['samples'].float()
                labels = batches['labels'].long()

                avg_probs = None
                for i, model in enumerate(models):
                    # Original
                    logits = model(data)
                    probs = F.softmax(logits, dim=1)
                    
                    # TTA: Add augmentations if use_tta is True (or always for this final push)
                    # Let's force TTA for the ensemble to maximize performance
                    
                    # Augmentation 1: Noise
                    noise = torch.randn_like(data) * 0.05
                    logits_noise = model(data + noise)
                    probs += F.softmax(logits_noise, dim=1)

                    # Augmentation 2: Scale (0.9)
                    logits_scale1 = model(data * 0.9)
                    probs += F.softmax(logits_scale1, dim=1)

                    # Augmentation 3: Scale (1.1)
                    logits_scale2 = model(data * 1.1)
                    probs += F.softmax(logits_scale2, dim=1)
                    
                    # Average the 4 views for this model
                    probs /= 4.0
                    
                    # Apply model weight
                    w = weights[i]
                    if avg_probs is None:
                        avg_probs = probs * w
                    else:
                        avg_probs += probs * w
                
                pred = avg_probs.argmax(dim=1)

                self.pred_labels = np.append(self.pred_labels, pred.cpu().numpy())
                self.true_labels = np.append(self.true_labels, labels.data.cpu().numpy())
        
        ens_acc, ens_f1 = self.calc_results_per_run()
        print(f'Ensemble Results - Acc: {ens_acc:.4f}, F1: {ens_f1:.4f}')
        return ens_acc, ens_f1
