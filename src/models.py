"""Two emotion regressors. Input (batch, 1, 128, time), output (batch, 2) = arousal, valence."""
from torch import nn


def conv_block(c_in, c_out):
    """Find local patterns, then halve both frequency and time."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                         nn.ReLU(), nn.MaxPool2d(2))


def conv_stack():
    return nn.Sequential(conv_block(1, 32), conv_block(32, 64),
                         conv_block(64, 128), conv_block(128, 128))


class CNN(nn.Module):
    """Averages over time, so it knows WHAT is in the clip but not the order."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.conv = conv_stack()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128 * 8, 64),
                                  nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        x = self.conv(x)              # (batch, 128, 8 frequency rows, time)
        x = x.mean(dim=3).flatten(1)  # average over time
        return self.head(x)


class CNNLSTM(nn.Module):
    """Same CNN, then an LSTM reads the time steps in order."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.conv = conv_stack()
        self.lstm = nn.LSTM(128 * 8, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 2))

    def forward(self, x):
        x = self.conv(x)                         # (batch, 128, 8, time)
        x = x.flatten(1, 2).transpose(1, 2)      # (batch, time, 1024)
        x, _ = self.lstm(x)
        return self.head(x.mean(dim=1))


MODELS = {"cnn": CNN, "cnn_lstm": CNNLSTM}
