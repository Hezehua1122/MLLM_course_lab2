"""论文语义编码、图文编码与 PDF 分段。"""
import os
import re
import unicodedata
from contextlib import closing
from functools import lru_cache

import numpy as np
import pypdfium2 as pdfium
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoTokenizer, BertModel, SiglipModel

PAPER_MODEL = os.getenv("PAPER_MODEL", "intfloat/multilingual-e5-small")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "google/siglip2-base-patch16-224")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def read_pages(path):
    with closing(pdfium.PdfDocument(path)) as doc:
        for number in range(len(doc)):
            with closing(doc[number]) as page, closing(page.get_textpage()) as textpage:
                text = unicodedata.normalize("NFKC", textpage.get_text_bounded())
            text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
            text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\xad]", "", text)
            text = " ".join(text.split())
            if text:
                yield number + 1, text


class PaperEncoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(PAPER_MODEL)
        self.model = BertModel.from_pretrained(PAPER_MODEL).eval().to(DEVICE)

    def split(self, path):
        # 保留原始页码，按词元位置截取原文，长段之间重叠 48 个词元。
        for page, text in read_pages(path):
            offsets = self.tokenizer(text, add_special_tokens=False, verbose=False,
                                     return_offsets_mapping=True)["offset_mapping"]
            for start in range(0, len(offsets), 272):
                end = min(start + 320, len(offsets))
                piece = text[offsets[start][0]:offsets[end - 1][1]].strip()
                if piece:
                    yield page, piece
                if end == len(offsets):
                    break

    @torch.inference_mode()
    def encode(self, texts, *, query=False):
        prefix = "query: " if query else "passage: "
        batches = []
        for i in range(0, len(texts), 24):
            inputs = self.tokenizer([prefix + s for s in texts[i:i + 24]], padding=True,
                                    max_length=512, truncation=True, return_tensors="pt").to(DEVICE)
            states = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            mean = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
            batches.append(F.normalize(mean).cpu().numpy())
        return np.concatenate(batches)


class ImageEncoder:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(IMAGE_MODEL, use_fast=False)
        self.model = SiglipModel.from_pretrained(IMAGE_MODEL).eval().to(DEVICE)

    @torch.inference_mode()
    def pictures(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(DEVICE)
        return F.normalize(self.model.get_image_features(**inputs)).cpu().numpy()

    @torch.inference_mode()
    def query(self, text):
        inputs = self.processor(text=[text.lower()], padding="max_length", max_length=64,
                                truncation=True, return_tensors="pt").to(DEVICE)
        return F.normalize(self.model.get_text_features(**inputs)).cpu().numpy()[0]


@lru_cache(maxsize=1)
def encoder(kind):
    return PaperEncoder() if kind == "paper" else ImageEncoder()
