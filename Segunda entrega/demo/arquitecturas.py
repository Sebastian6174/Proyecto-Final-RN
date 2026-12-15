"""Arquitecturas y limpieza de texto que usa la demo de Streamlit.

Es una copia de las clases del cuaderno (sección «Modelos»), con los mismos nombres de capas, para que
los pesos guardados en `salidas/<experimento>/modelos/` se carguen sin depender del cuaderno.
La celda «Comprobación» de la sección Demo del cuaderno verifica que esta copia da exactamente las
mismas salidas que los modelos del cuaderno; si se cambia una arquitectura allá, hay que cambiarla aquí.
"""
import re

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def limpiar_texto(texto: str) -> str:
    # Misma limpieza que clean_text del cuaderno: minúsculas, sin correos, solo letras a-z y espacios
    texto = re.sub(r'\S+@\S+', '', texto.lower())
    texto = re.sub(r'[^a-z\s]', '', texto)
    return re.sub(r'\s+', ' ', texto).strip()


class MeanMaxPooling(nn.Module):
    def forward(self, out, mask):
        lengths = mask.sum(dim=1).clamp(min=1)
        mean = (out * mask).sum(dim=1) / lengths
        mx = out.masked_fill(~mask, -1e4).max(dim=1).values
        return torch.cat([mean, mx], dim=1)


class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, out, mask):
        s = self.score(out).masked_fill(~mask, -1e4)
        a = torch.softmax(s, dim=1)
        return (a * out).sum(dim=1)


class RecurrentClassifier(nn.Module):
    ARCHITECTURES = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}

    def __init__(self, emb_dim, vocab_size, hidden_dim, output_dim, n_layers=1, pooling='last', p_drop=0.2,
                 bidirectional=False, arch='rnn'):
        super().__init__()
        self.arch = arch
        self.bidirectional = bidirectional

        self.emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb_dim, padding_idx=0)
        self.drop_emb = nn.Dropout(p_drop)
        self.cell = self.ARCHITECTURES[arch](emb_dim, hidden_dim, num_layers=n_layers, batch_first=True,
                                             bidirectional=bidirectional, dropout=p_drop if n_layers > 1 else 0.0)

        out_dim = hidden_dim * (2 if bidirectional else 1)
        if pooling == 'meanmax':
            self.pool, fc_in = MeanMaxPooling(), 2 * out_dim
        elif pooling == 'attention':
            self.pool, fc_in = AttentionPooling(out_dim), out_dim
        else:
            self.pool, fc_in = None, out_dim

        self.drop_out = nn.Dropout(p_drop)
        self.fc = nn.Linear(fc_in, output_dim)

    def estados(self, x):
        # Estados de todos los tokens (relleno a la longitud de x) y último estado oculto
        lengths = (x != 0).sum(dim=1).clamp(min=1)
        emb = self.drop_emb(self.emb(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h_n = self.cell(packed)
        if self.arch == 'lstm':
            h_n = h_n[0]
        return out, h_n

    def forward(self, x):
        out, h_n = self.estados(x)
        if self.pool is None:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1) if self.bidirectional else h_n[-1]
        else:
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
            h = self.pool(out, (x != 0).unsqueeze(-1))
        return self.fc(self.drop_out(h))


class TransformerClassifier(nn.Module):
    def __init__(self, d_model, nhead, n_layers, p_drop, max_len, vocab_size, output_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop_emb = nn.Dropout(p_drop)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                           dropout=p_drop, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop_out = nn.Dropout(p_drop)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x):
        pad_mask = (x == 0)
        pad_mask[:, 0] = False
        positions = torch.arange(x.size(1), device=x.device)
        h = self.drop_emb(self.emb(x) + self.pos(positions))
        h = self.norm(self.encoder(h, src_key_padding_mask=pad_mask))
        mask = (~pad_mask).unsqueeze(-1)
        h = (h * mask).sum(dim=1) / mask.sum(dim=1)
        return self.fc(self.drop_out(h))


def build_model(cfg: dict, max_len: int, vocab_size: int, embedding_dim: int, n_classes: int) -> nn.Module:
    # Igual que build_model del cuaderno, con los tamaños globales pasados como argumentos
    if cfg['model'] == 'transformer':
        return TransformerClassifier(d_model=int(cfg['d_model']), nhead=int(cfg['nhead']),
                                     n_layers=int(cfg['n_layers']), p_drop=float(cfg['p_drop']),
                                     max_len=max_len, vocab_size=vocab_size, output_dim=n_classes)
    return RecurrentClassifier(emb_dim=embedding_dim, vocab_size=vocab_size, hidden_dim=int(cfg['hidden_dim']),
                               output_dim=n_classes, n_layers=int(cfg['n_layers']), pooling=cfg['pooling'],
                               p_drop=float(cfg['p_drop']), bidirectional=bool(int(cfg.get('bidirectional', 0))),
                               arch=cfg['model'])


@torch.no_grad()
def pesos_atencion(model: RecurrentClassifier, ids: list) -> np.ndarray:
    # Peso de atención de cada token (suma 1). Solo para modelos recurrentes con pooling de atención
    x = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    out, _ = model.estados(x)
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
    s = model.pool.score(out).masked_fill(~(x != 0).unsqueeze(-1), -1e4)
    return torch.softmax(s, dim=1)[0, :, 0].cpu().numpy()
