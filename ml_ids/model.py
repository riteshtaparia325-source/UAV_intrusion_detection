import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len=30, num_features=10, hidden_dim1=32, hidden_dim2=16):
        super(LSTMAutoencoder, self).__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        
        # --- Encoder ---
        self.encoder_lstm1 = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim1,
            batch_first=True
        )
        self.encoder_lstm2 = nn.LSTM(
            input_size=hidden_dim1,
            hidden_size=hidden_dim2,
            batch_first=True
        )
        
        # --- Decoder ---
        self.decoder_lstm1 = nn.LSTM(
            input_size=hidden_dim2,
            hidden_size=hidden_dim2,
            batch_first=True
        )
        self.decoder_lstm2 = nn.LSTM(
            input_size=hidden_dim2,
            hidden_size=hidden_dim1,
            batch_first=True
        )
        self.output_layer = nn.Linear(hidden_dim1, num_features)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, num_features)
        batch_size = x.size(0)
        
        # 1. Encode
        out, _ = self.encoder_lstm1(x)
        _, (h_n, _) = self.encoder_lstm2(out)
        
        # Latent representation from final hidden state: shape (batch_size, hidden_dim2)
        latent = h_n[-1]
        
        # 2. Repeat latent vector across the time steps
        repeated_latent = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        
        # 3. Decode
        dec_out1, _ = self.decoder_lstm1(repeated_latent)
        dec_out2, _ = self.decoder_lstm2(dec_out1)
        
        # 4. Project back to original feature dimensions
        reconstruction = self.output_layer(dec_out2)
        return reconstruction
