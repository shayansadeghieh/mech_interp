"""Small real Qwen checkpoint for offline CPU/MPS integration tests."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from activation_monitor.runtime import FrozenModel, ModelSpec


@pytest.fixture
def tiny_checkpoint(tmp_path):
    path = tmp_path / "model"
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "<pad>": 1, "<eos>": 2, "hello": 3}))
    tokenizer.pre_tokenizer = Whitespace()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template="{% for message in messages %}{{ message['content'] }} {% endfor %}",
    )
    wrapped.save_pretrained(path)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=4,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
            pad_token_id=1,
            eos_token_id=2,
        )
    )
    model.save_pretrained(path)
    return path


@pytest.fixture
def tiny_runtime(tiny_checkpoint):
    return FrozenModel.load(ModelSpec(str(tiny_checkpoint)), torch.device("cpu"))
