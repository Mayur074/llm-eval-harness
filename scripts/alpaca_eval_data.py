"""The AlpacaEval 2.0 judge annotations shared by experiments 1 and 3, pinned and checksummed.

Source: https://github.com/tatsu-lab/alpaca_eval (Apache-2.0), one commit. For each of 18
models, the weighted GPT-4 Turbo judge compared the model's answer (`output_2`) with the
gpt4_1106_preview reference (`output_1`) on the same 805 instructions. Files are fetched
into a git-ignored directory and checked against a sha256 so an upstream change can't
silently change a result.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

log = logging.getLogger("alpaca_eval_data")

COMMIT = "cd543a149df89434d8a54582c0151c0b945c3d20"
BASE_URL = f"https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/{COMMIT}/results/"
ANNOTATOR = "weighted_alpaca_eval_gpt4_turbo"
FILES = {
    "Meta-Llama-3-70B-Instruct": "48cb3d6b3c9beda85ccbbd2dff2bd6ceec985f456a3a7623e8485d6515a617c5",
    "Meta-Llama-3-8B-Instruct": "b5756aa0a8887d30a6bd40bccd25c3710504b9e123ebe74f7d05720100dfe122",
    "Meta-Llama-3.1-405B-Instruct-Turbo": "4ee8a32087d50bc7d9b3f433754cba2023144894a651ac68eadd4bd922d9f44c",
    "Meta-Llama-3.1-70B-Instruct-Turbo": "7b265405ef991b377921a79d846279660f4e10fbb724c32029305e1fa7d1fafb",
    "Mistral-7B-Instruct-v0.2": "e12baf79e31f6d905349cbf256181995cf933c02e004494708713bb4bd0bc255",
    "Mixtral-8x22B-Instruct-v0.1": "94ee902126bbd76cf3a4363e934d55e237f14b24f8afe3d8322824ca5517845c",
    "Mixtral-8x7B-Instruct-v0.1": "6a1aa6703ca9aa3ef40c354f5ad74c942a1e255f10ed8ae543152bcfb4704e52",
    "Qwen2-72B-Instruct": "0296c2ffcffcc1ddf32961867638eebcb20f6d86e594ac03f72d5ca2b225eeb3",
    "claude-3-opus-20240229": "8cb27b8cd34d83d8d48fdc823bf93f12818fb49c2ee616be2ed3b0ef6028b09d",
    "claude-3-sonnet-20240229": "363d92503c18178fc2f3fe4015167b278487523112b093a7f2d6212121b3d550",
    "gemini-pro": "96a8aa1f61d9294d69d2bd8f6c3107fceb860db2e097bac62c51dedc1216ff33",
    "gpt-3.5-turbo-1106": "4558bed562144780dfcdd5ff55cafc17d76eea62eca143cfcc7ac5f3c154de10",
    "gpt-4o-2024-05-13": "f9db1a0f12d0365b534a0ba6b4741c81bbd016ccde4a7791d525c027883d5a77",
    "gpt-4o-mini-2024-07-18": "07951c3b8b530f7364715dd8eda89da137eb5836b7f0ec76b1b82ec275f8fba8",
    "gpt4_0314": "aed458cd582095e1ff89d70ea7aadb274caca7c6a264399ac9d0d93e0c07d257",
    "llama-2-7b-chat-hf": "6843496379f3c8cb30b1ee1b8ab689c2ea802d1b726eed3813030c305839de55",
    "mistral-large-2402": "37aac037d39971b36d355766aa26ce1993cba169e12de2c2ee9c319dcc256306",
    "yi-large-preview": "70b1af1e47f4a49f2dd96596d9006f357d0483a3c27dd05d0a29a104fbf93b81",
}
# Published AlpacaEval 2.0 win rates, copied from src/alpaca_eval/leaderboards/data_AlpacaEval_2/
# weighted_alpaca_eval_gpt4_turbo_leaderboard.csv, used as a load check.
PUBLISHED_WIN_RATE = {
    "Meta-Llama-3-70B-Instruct": 33.17785695886864,
    "Meta-Llama-3-8B-Instruct": 22.56990260931677,
    "Meta-Llama-3.1-405B-Instruct-Turbo": 39.10666895419877,
    "Meta-Llama-3.1-70B-Instruct-Turbo": 39.12691443804968,
    "Mistral-7B-Instruct-v0.2": 14.722772657714286,
    "Mixtral-8x22B-Instruct-v0.1": 22.21017054750302,
    "Mixtral-8x7B-Instruct-v0.1": 18.25531762637268,
    "Qwen2-72B-Instruct": 29.8527557752399,
    "claude-3-opus-20240229": 29.10526953334248,
    "claude-3-sonnet-20240229": 25.556325292273296,
    "gemini-pro": 18.177644540571432,
    "gpt-3.5-turbo-1106": 9.177964561962735,
    "gpt-4o-2024-05-13": 51.32757578249279,
    "gpt-4o-mini-2024-07-18": 44.65413862507926,
    "gpt4_0314": 22.073258928708075,
    "llama-2-7b-chat-hf": 4.961339547167702,
    "mistral-large-2402": 21.43877598137888,
    "yi-large-preview": 57.46724251946292,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(data_dir: Path, download: bool) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for model, digest in FILES.items():
        path = data_dir / f"{model}.json"
        if not path.exists():
            if not download:
                raise SystemExit(f"{path} missing; rerun with --download")
            url = f"{BASE_URL}{model}/{ANNOTATOR}/annotations.json"
            log.info("downloading %s", url)
            urllib.request.urlretrieve(url, path)
        if sha256(path) != digest:
            raise SystemExit(f"{path} does not match the pinned sha256; upstream data changed")
