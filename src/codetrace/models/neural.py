from __future__ import annotations

import torch
from torch import nn


class DKTModel(nn.Module):
    """Deep Knowledge Tracing with a causally shifted interaction sequence."""

    def __init__(
        self,
        num_skills: int,
        embedding_dim: int = 32,
        hidden_dim: int = 48,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.model_name = "dkt"
        self.num_skills = num_skills
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.interaction_embedding = nn.Embedding(num_skills * 2, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            num_layers=1,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, num_skills)

    def forward(self, question: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        interaction = question.long() + self.num_skills * response.long()
        embedded = self.interaction_embedding(interaction)
        states, _ = self.lstm(embedded)
        states = self.norm(states)
        return self.output(self.dropout(states))

    def predict_one_step(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits for the item immediately after each observed prefix."""
        return self.forward(question[:, :-1], response[:, :-1])

    def predict_mastery_logits(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
    ) -> torch.Tensor:
        """Return skill logits after observing the complete sequence."""
        return self.forward(question, response)[:, -1, :]

    def config(self) -> dict[str, object]:
        return {
            "num_skills": self.num_skills,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout_rate,
        }


class SaktAttentionBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embedding_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        hidden = self.attention_norm(query + self.attention_dropout(attended))
        forwarded = self.feed_forward(hidden)
        return self.ffn_norm(hidden + self.ffn_dropout(forwarded))


class SAKTModel(nn.Module):
    """Self-Attentive Knowledge Tracing with causal response history."""

    def __init__(
        self,
        num_skills: int,
        max_sequence_length: int = 128,
        embedding_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.model_name = "sakt"
        self.num_skills = num_skills
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.interaction_embedding = nn.Embedding(num_skills * 2, embedding_dim)
        self.skill_embedding = nn.Embedding(num_skills, embedding_dim)
        self.position_embedding = nn.Embedding(max_sequence_length + 2, embedding_dim)
        self.blocks = nn.ModuleList(
            [SaktAttentionBlock(embedding_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(embedding_dim, 1)

    def predict_one_step(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
    ) -> torch.Tensor:
        history = self.interaction_embedding(
            question[:, :-1].long() + self.num_skills * response[:, :-1].long()
        )
        history, query = self._prepare_training_positions(history, question)
        sequence_length = history.shape[1]
        causal = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=history.device),
            diagonal=1,
        )
        for block in self.blocks:
            query = block(query, history, history, attn_mask=causal)
        return self.output(self.dropout(query)).squeeze(-1)

    def _prepare_training_positions(
        self,
        history: torch.Tensor,
        target_question: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_length = history.shape[1]
        positions = torch.arange(sequence_length, device=history.device)
        history = history + self.position_embedding(positions).unsqueeze(0)
        query = self.skill_embedding(target_question[:, 1:].long())
        if query.shape[1] != sequence_length:
            query = self.skill_embedding(target_question[:, :sequence_length].long())
        query = query + self.position_embedding(positions).unsqueeze(0)
        return history, query

    def predict_mastery_logits(
        self,
        history_question: torch.Tensor,
        history_response: torch.Tensor,
        skill_queries: torch.Tensor,
    ) -> torch.Tensor:
        """Attend from every candidate skill to the complete response history."""
        interaction = history_question.long() + self.num_skills * history_response.long()
        history = self.interaction_embedding(interaction)
        history_length = history.shape[1]
        history_positions = torch.arange(history_length, device=history.device)
        history = history + self.position_embedding(history_positions).unsqueeze(0)
        query = self.skill_embedding(skill_queries.long())
        final_position = torch.full(
            (skill_queries.shape[0],),
            min(history_length, self.max_sequence_length),
            dtype=torch.long,
            device=history.device,
        )
        query = query + self.position_embedding(final_position).unsqueeze(1)
        for block in self.blocks:
            query = block(query, history, history)
        return self.output(self.dropout(query)).squeeze(-1)

    def config(self) -> dict[str, object]:
        return {
            "num_skills": self.num_skills,
            "max_sequence_length": self.max_sequence_length,
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
        }


def build_neural_model(
    model_type: str,
    num_skills: int,
    max_sequence_length: int = 128,
    *,
    embedding_dim: int = 32,
    hidden_dim: int = 48,
    num_heads: int = 4,
    num_layers: int = 2,
    dropout: float = 0.15,
) -> DKTModel | SAKTModel:
    if model_type == "dkt":
        return DKTModel(
            num_skills=num_skills,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    if model_type == "sakt":
        return SAKTModel(
            num_skills=num_skills,
            max_sequence_length=max_sequence_length,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported neural model: {model_type}")
