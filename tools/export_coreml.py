"""Export one pinned model from local weights. See README.md for setup."""

import argparse
from pathlib import Path
import json
import shutil

import coremltools as ct
import numpy as np
import torch
from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer


class ExportModel(torch.nn.Module):
    def __init__(self, model, embedding):
        super().__init__()
        self.bert = model if embedding else model.bert
        self.classifier = None if embedding else model.classifier

    def forward(self, input_ids, attention_mask):
        hidden = self.bert.embeddings(input_ids=input_ids)
        # A finite penalty keeps the attention mask safe in FP16.
        penalty = (1.0 - attention_mask[:, None, None, :].to(hidden.dtype)) * -10_000.0
        hidden = self.bert.encoder(hidden, attention_mask=penalty, return_dict=False)[0]
        if self.classifier is not None:
            return self.classifier(hidden)
        return pool(hidden, attention_mask)


class EntityModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids, attention_mask=attention_mask, return_dict=False)[0]


def pool(hidden, attention_mask):
    weights = attention_mask[:, :, None].to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["e5", "pos", "ner"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(4)
    embedding = args.kind == "e5"
    loader = AutoModel if embedding else AutoModelForTokenClassification
    model = loader.from_pretrained(
        args.weights, local_files_only=True, attn_implementation="eager"
    ).eval()
    ner = args.kind == "ner"
    wrapper = (EntityModel(model) if ner else ExportModel(model, embedding)).eval()
    shape = (1, 256 if embedding else 512)
    ids = torch.arange(shape[1], dtype=torch.int32).unsqueeze(0)
    mask = torch.ones_like(ids)
    mask[:, 32:] = 0
    with torch.no_grad():
        reference = model(ids, attention_mask=mask, return_dict=False)[0]
        if embedding:
            reference = pool(reference, mask)
        torch.testing.assert_close(wrapper(ids, mask), reference)
        traced = torch.jit.trace(wrapper, (ids, mask))

    args.assets.mkdir(parents=True, exist_ok=True)
    package = ct.convert(
        traced,
        source="pytorch",
        inputs=[
            ct.TensorType(name="input_ids", shape=shape, dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=shape, dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        # DistilBERT's padding penalty is outside the range of FP16.
        compute_precision=ct.precision.FLOAT32 if ner else ct.precision.FLOAT16,
        skip_model_load=True,
    )
    package.save(str(args.assets / f"{args.kind}.mlpackage"))
    if embedding:
        shutil.copyfile(args.weights / "tokenizer.json", args.assets / "e5-tokenizer.json")
    else:
        if ner:
            tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
            tokenizer.backend_tokenizer.save(str(args.assets / "ner-tokenizer.json"))
        else:
            shutil.copyfile(args.weights / "vocab.txt", args.assets / "pos-vocab.txt")
        labels = [model.config.id2label[index] for index in range(model.config.num_labels)]
        (args.assets / f"{args.kind}-labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main()
