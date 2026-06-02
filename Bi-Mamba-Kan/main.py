import os
import argparse
import warnings
from trainer import trainer
import sklearn.exceptions
warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)

parser = argparse.ArgumentParser()

# ========  Experiments Name ================
parser.add_argument('--save_dir',               default='experiments_logs',         type=str, help='Directory containing all experiments')
parser.add_argument('--experiment_description', default='Exp1',   type=str, help='experiment name')
parser.add_argument('--run_description',        default='run1',     type=str, help='run name')

# ========= Select the DATASET ==============
parser.add_argument('--dataset',                default='mit',           type=str, help='mit, ptb')
parser.add_argument('--seed_id',                default='0',             type=str, help='to fix a seed while training')

# ========= Experiment settings ===============
parser.add_argument('--data_path',              default=r'data',           type=str,   help='Path containing dataset')

parser.add_argument('--num_runs',               default=1,                 type=int,   help='Number of consecutive run with different seeds')
parser.add_argument('--device',                 default='cuda:0',            type=str,   help='cpu or cuda')
parser.add_argument('--gpu_id',                 default=None,                  type=int,   help='GPU ID to use (optional)')
parser.add_argument('--use_amp',                action='store_true',  help='Use automatic mixed precision')
parser.add_argument('--use_dataparallel',       action='store_true',  help='Use DataParallel for multi-GPU')
parser.add_argument('--use_tta',                action='store_true',  help='Use Test Time Augmentation')
parser.add_argument('--eval_only',              action='store_true',  help='Run only evaluation')
parser.add_argument('--ensemble_seeds',         default=[],           nargs='+', type=int, help='List of seeds for ensemble')
parser.add_argument('--transfer_from',          default=None,         type=str,   help='Path to checkpoint for transfer learning')
parser.add_argument('--num_epochs',             default=None,         type=int,   help='Number of epochs (overrides hparams)')
parser.add_argument('--resume',                 action='store_true',  help='Resume from existing experiment folder without timestamping')


args = parser.parse_args()

if __name__ == "__main__":
    trainer = trainer(args)
    if args.ensemble_seeds:
        trainer.evaluate_ensemble(args.ensemble_seeds)
    elif args.eval_only:
        trainer.test()
    else:
        trainer.train()
