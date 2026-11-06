"""Export the pinned BGE Chinese encoder once for the Rust benchmark."""

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from transformers import AutoModel


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        embeddings = self.model.embeddings(input_ids=input_ids)
        # Keep the padding penalty finite in FP16. Its softmax contribution is zero.
        mask = (1.0 - attention_mask[:, None, None, :].to(embeddings.dtype)) * -10_000.0
        states = self.model.encoder(embeddings, attention_mask=mask, return_dict=False)[0]
        return states[:, 0, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = Encoder(
        AutoModel.from_pretrained(
            args.weights, local_files_only=True, use_safetensors=True,
            attn_implementation="eager",
        ).eval()
    ).eval()
    shape = (1, 192)
    ids = torch.ones(shape, dtype=torch.int32)
    mask = torch.ones_like(ids)
    mask[:, 64:] = 0
    inputs = (ids, mask)
    with torch.no_grad():
        original = model.model(ids, attention_mask=mask, return_dict=False)[0][:, 0, :]
        torch.testing.assert_close(model(*inputs), original)
        traced = torch.jit.trace(model, inputs)
    package = ct.convert(
        traced,
        source="pytorch",
        inputs=[
            ct.TensorType(name="input_ids", shape=shape, dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=shape, dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="embedding", dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    package.save(str(args.output))


if __name__ == "__main__":
    main()
