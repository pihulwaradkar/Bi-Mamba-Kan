

# ==================== DENOISED DATASETS ====================

class incart_denoised_balanced():
    def __init__(self):
        super(incart_denoised_balanced, self).__init__()
        # data parameters (Denoised Balanced INCART)
        self.num_classes = 4
        self.class_names = ['N', 'S', 'V', 'F']
        self.sequence_len = 186
        
        # Balanced dataset - equal class weights
        self.class_weights = [1.0, 1.0, 1.0, 1.0]

        # model configs - LARGER MODEL for better minority class learning
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3  # Increased dropout for regularization

        # Increased capacity
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class mit_denoised():
    def __init__(self):
        super(mit_denoised, self).__init__()
        # data parameters (Denoised MIT-BIH)
        self.num_classes = 5
        self.class_names = ['N', 'S', 'V', 'F', 'Q']
        self.sequence_len = 186

        # model configs
        self.input_channels = 1
        self.kernel_size = 8
        self.stride = 1
        self.dropout = 0.3  # Increased dropout (Optimized)

        # features - Increased capacity (Optimized)
        self.mid_channels = 128
        self.final_out_channels = 512

        # Transformer
        self.trans_dim = 30
        self.num_heads = 5


class ptb_denoised():
    def __init__(self):
        super(ptb_denoised, self).__init__()
        # data parameters (Denoised PTB)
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
