def get_hparams_class(dataset_name):
    """Return the algorithm class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(dataset_name))
    return globals()[dataset_name]


class supervised():
    def __init__(self):
        super(supervised, self).__init__()
        self.train_params = {
            'num_epochs': 200,
            'batch_size': 64,  # Reverted to 64 for stability on large datasets
            'weight_decay': 1e-4,
            'learning_rate': 1e-4,  # Reduced LR for stability under AMP/fine-tuning
            'feature_dim': 30  # Matches trans_dim from data_configs
        }

# Aliases for other datasets to use the same supervised params
class mit(supervised): pass
class ptb(supervised): pass
class incart(supervised): pass
class incart_real(supervised): pass
class ecg_arrhythmia(supervised): pass
class incart_real_large(supervised): pass
class ecg_arrhythmia_large(supervised): pass
class incart_real_balanced(supervised): pass
class ecg_arrhythmia_balanced(supervised): pass
class mit_optimized(supervised): pass
# Denoised datasets
class incart_denoised_balanced(supervised): pass
class mit_denoised(supervised): pass
class ptb_denoised(supervised): pass