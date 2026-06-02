def get_dataset_class(dataset_name):
    """Return the algorithm class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


class mit():
    def __init__(self):
        super(mit, self).__init__()
        # data parameters
        self.num_classes = 5
        self.class_names = ['N', 'S', 'V', 'F', 'Q']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3 

        # features
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class ptb():
    def __init__(self):
        super(ptb, self).__init__()
        # data parameters
        self.num_classes = 2
        self.class_names = ['normal', 'abnormal']
        self.sequence_len = 188

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class incart():
    def __init__(self):
        super(incart, self).__init__()
        # data parameters
        self.num_classes = 5
        self.class_names = ['N', 'S', 'V', 'F', 'Q']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class incart_real():
    def __init__(self):
        super(incart_real, self).__init__()
        # data parameters
        self.num_classes = 4
        self.class_names = ['N', 'S', 'V', 'F']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class ecg_arrhythmia():
    def __init__(self):
        super(ecg_arrhythmia, self).__init__()
        # data parameters
        self.num_classes = 2
        self.class_names = ['Normal', 'Abnormal']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class incart_real_large():
    def __init__(self):
        super(incart_real_large, self).__init__()
        # data parameters
        self.num_classes = 4
        self.class_names = ['N', 'S', 'V', 'F']
        self.sequence_len = 186
        
        self.class_weights = [0.52, 6.45, 1.94, 11.98]

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class ecg_arrhythmia_large():
    def __init__(self):
        super(ecg_arrhythmia_large, self).__init__()
        # data parameters
        self.num_classes = 2
        self.class_names = ['Normal', 'Abnormal']
        self.sequence_len = 186
        
        self.class_weights = [1.0, 1.0] 

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class incart_real_balanced():
    def __init__(self):
        super(incart_real_balanced, self).__init__()
        # data parameters (Balanced INCART)
        self.num_classes = 4
        self.class_names = ['N', 'S', 'V', 'F']
        self.sequence_len = 186
        
        # Corrected weights for imbalance (N=28730, others=5000)
        self.class_weights = [0.38, 2.18, 2.18, 2.18]

        # model configs - LARGER MODEL
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3

        # Increased capacity
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class ecg_arrhythmia_balanced():
    def __init__(self):
        super(ecg_arrhythmia_balanced, self).__init__()
        # data parameters
        self.num_classes = 2
        self.class_names = ['Normal', 'Abnormal']
        self.sequence_len = 186
        
        self.class_weights = [1.0, 1.0]

        # model configs - LARGER MODEL
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3

        # Increased capacity
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class mit_optimized():
    def __init__(self):
        super(mit_optimized, self).__init__()
        # data parameters
        self.num_classes = 5
        self.class_names = ['N', 'S', 'V', 'F', 'Q']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3

        # features - Increased capacity
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


# ==================== DENOISED DATASETS ====================

class incart_denoised_balanced():
    def __init__(self):
        super(incart_denoised_balanced, self).__init__()
        # data parameters
        self.num_classes = 4
        self.class_names = ['N', 'S', 'V', 'F']
        self.sequence_len = 186
        
        self.class_weights = [0.38, 2.18, 2.18, 2.18]

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3

        # features
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class mit_denoised():
    def __init__(self):
        super(mit_denoised, self).__init__()
        # data parameters
        self.num_classes = 5
        self.class_names = ['N', 'S', 'V', 'F', 'Q']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3

        # features
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class ptb_denoised():
    def __init__(self):
        super(ptb_denoised, self).__init__()
        # data parameters
        self.num_classes = 2
        self.class_names = ['normal', 'abnormal']
        self.sequence_len = 188

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 64
        self.final_out_channels = 256

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5