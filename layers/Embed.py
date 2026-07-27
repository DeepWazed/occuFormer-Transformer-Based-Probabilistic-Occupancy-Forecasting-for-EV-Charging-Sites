import torch
import torch.nn as nn
import math



class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # Ensure batch size is considered
        batch_size = x.size(0)  # Get the batch size
        pe = self.pe[:, :x.size(1)]  # Get positional encodings for the current sequence length
        return pe.repeat(batch_size, 1, 1)  # Repeat along the batch dimension



class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = self.value_embedding(
                x) + self.temporal_embedding(x_mark) + self.position_embedding(x)
        return self.dropout(x)
        
class PatchEmbedding(nn.Module):
    def __init__(self, patch_size, d_model):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.linear_proj = nn.Linear(patch_size, d_model)

    def forward(self, x):
        # x shape: (batch_size, seq_len, num_features)
        batch_size, seq_len, num_features = x.shape
        # Split the sequence into patches
        num_patches = seq_len // self.patch_size
        x = x[:, :num_patches * self.patch_size, :]  # Ensure that the sequence length is divisible by patch_size
        x = x.view(batch_size, num_patches, self.patch_size * num_features)  # Reshape to (batch_size, num_patches, patch_size * num_features)
        x = self.linear_proj(x)  # Project to (batch_size, num_patches, d_model)
        return x


class DataEmbedding_inverted(nn.Module):
    def __init__(self, seq_len, d_model, num_vars, neighbors=16,embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.num_vars = num_vars
        self.neighbors = neighbors
        self.positional_embedding = PositionalEmbedding(d_model=d_model, max_len=seq_len)
        self.dropout = nn.Dropout(p=dropout)
        # MLP to aggregate neighbors
        self.mlp = nn.Sequential(
            nn.Linear(num_vars * neighbors, num_vars),
            nn.ReLU(),
            nn.Linear(num_vars, num_vars)
        )
        # Variables from x, x_mark (4) => ACN and UK 5 and patched neighbors

        self.value_embedding = nn.Linear(2*num_vars + 4, d_model)

    def aggregate_neighbors(self, x_patches, timestamp_id, seq_len):
        """
        Aggregates the neighbours around a specific timestamp
        """
        neighbor_features = []
        half_range = self.neighbors // 2
        if self.neighbors % 2 == 1:
            offset = 1
        else:
            offset = 0
        for neighbor_offset in range(-half_range, half_range + offset):  # [-2, -1, 0, 1, 2]
            neighbor_idx = timestamp_id + neighbor_offset

            # Handle boundary conditions by mirroring
            if 0 <= neighbor_idx < seq_len:
                neighbor_features.append(x_patches[:, :, neighbor_idx])
            elif neighbor_idx < 0:
                neighbor_features.append(x_patches[:, :, abs(neighbor_idx)])  # Spiegelung am Anfang
            else:
                neighbor_features.append(x_patches[:, :, 2 * seq_len - neighbor_idx - 1])  # Spiegelung am Ende
        # Stack the features of the neighbours and aggregate them through the MLP
        neighbor_features = torch.cat(neighbor_features, dim=1)

        aggregated = self.mlp(neighbor_features)
        return aggregated


    def patching_neighborhood(self, x):
      aggregated_results = []

      seq_len = x.shape[2]
    # Iterate over each timestamp in the sequence
      for timestamp_id in range(seq_len):
        # Extract patches centered around the current timestamp
        aggregated = self.aggregate_neighbors(x, timestamp_id, seq_len)


        aggregated_results.append(aggregated)
    # Stack the aggregated results for all timestamps
      aggregated_results = torch.stack(aggregated_results, dim=2)  # [Batch, Variate, seq_len]
      return aggregated_results


    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        x_mark = x_mark.permute(0, 2, 1)
        # x: [Batch, Variate, Time(seq_len)]

        x_aggregate = self.patching_neighborhood(x)



        pos_emb = self.positional_embedding(x_aggregate)  # [Batch, seq_len, d_model]

        pos_emb = pos_emb.permute(0, 2, 1)
        # adding positional embedding to the aggregated neighbors
        x_aggregate = x_aggregate + pos_emb

        # Concatenate original x with aggregated neighbors
        x_expanded = torch.cat([x, x_aggregate], dim=1)


        if x_mark is None:
            x_combined = x_expanded
        else:
            x_combined = torch.cat([x_mark, x_expanded], dim=1)  # Concatenate along variate dimension

        # pos_emb = self.positional_embedding(x_expanded)


        x_combined = x_combined.permute(0,2,1)
        x = self.value_embedding(x_combined)

        return self.dropout(x)

class DataEmbedding_inverted_native(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted_native, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            # the potential to take covariates (e.g. timestamps) as tokens
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)
