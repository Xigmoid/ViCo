"""Evaluate an RL-trained ViCo checkpoint on validation cases.

Greedy decoding (temperature 0, matching verl's val protocol), 3 ReAct turns,
same reward as training (last-success round similarity).  Runs the real
``vico_agent`` AgentLoop against a local vLLM OpenAI-compatible endpoint.

Requires the RL environment (``verl``, ``torch``, ``transformers``,
``omegaconf``, ``httpx``, ``pandas``) and a running inference server::

    python -m vico.rl.eval \
        --parquet data/rl/vico_val.parquet \
        --rows 0 1 2 \
        --model /path/to/model \
        --base-url http://127.0.0.1:8999/v1
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pil_to_data_uri(img: Any, max_side: int = 1280) -> str:
    from PIL import Image

    if isinstance(img, (str, Path)):
        with Image.open(img) as im:
            img = im.convert("RGB")
    else:
        img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _to_openai_messages(conversation: List[Dict[str, Any]], image_data: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
    """Convert the AgentLoop's semantic conversation into OpenAI chat messages.

    Images appear in the conversation in the same order as ``visible_images``
    (reference first, then fed-back renders); PIL images are inlined as data
    URLs because the evaluation endpoint cannot read worker-local files.
    """
    images = iter(list(image_data or []))
    messages: List[Dict[str, Any]] = []
    for msg in conversation:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        items: List[Dict[str, Any]] = []
        for item in content or []:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "image":
                img = next(images, None)
                if img is None:
                    src = item.get("image")
                    if not src or not Path(str(src).replace("file://", "")).is_file():
                        continue
                    img = str(src).replace("file://", "")
                items.append({"type": "image_url", "image_url": {"url": _pil_to_data_uri(img)}})
            elif item_type == "image_url":
                items.append(item)
            elif item_type == "text":
                items.append({"type": "text", "text": item.get("text", "")})
        messages.append({"role": role, "content": items})
    return messages


class OpenAICompatServerManager:
    """Minimal ``server_manager`` adapter for evaluating with an OpenAI-compatible server.

    ``ViCoAgentLoop`` normally calls verl's vLLM server manager with token-in /
    token-out; here the prompt tokens are decoded back from ``loop.conversation``
    and sent to the OpenAI chat-completions endpoint, and the reply text is
    tokenized so the loop's token accounting and masking stay unchanged.
    """

    def __init__(self, loop: Any, base_url: str, model: str,
                 api_key: str = "EMPTY", timeout: float = 300.0) -> None:
        self.loop = loop
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.calls = 0

    async def generate(self, request_id: str, *, prompt_ids: List[int],
                       sampling_params: Dict[str, Any],
                       image_data: Optional[List[Any]] = None,
                       mm_processor_kwargs: Any = None) -> SimpleNamespace:
        import httpx

        self.calls += 1
        payload = {
            "model": self.model,
            "messages": _to_openai_messages(self.loop.conversation, image_data),
            "temperature": float(sampling_params.get("temperature", 0.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "max_tokens": int(sampling_params.get("max_tokens") or 2048),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_err: Optional[Exception] = None
        for _ in range(2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(f"{self.base_url}/chat/completions",
                                             json=payload, headers=headers)
                    resp.raise_for_status()
                    text = resp.json()["choices"][0]["message"].get("content") or ""
                token_ids = self.loop.tokenizer.encode(text, add_special_tokens=False)
                return SimpleNamespace(token_ids=token_ids, log_probs=None)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"OpenAI-compatible endpoint failed for {request_id}: {last_err}")


async def main(args: argparse.Namespace) -> None:
    import httpx  # noqa: F401 - surface a clear error before verl imports
    import pandas as pd
    from omegaconf import OmegaConf
    from transformers import AutoProcessor, AutoTokenizer

    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.utils.dataset.rl_dataset import RLHFDataset

    from vico.rl.agent_loop import ViCoAgentLoop

    df = pd.read_parquet(args.parquet)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    processor = AutoProcessor.from_pretrained(args.model)

    cfg = OmegaConf.create({
        "actor_rollout_ref": {"rollout": {
            "prompt_length": 16384,
            "response_length": 16384,
            "multi_turn": {"max_assistant_turns": args.max_turns},
        }},
    })
    data_cfg = OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})

    results = []
    for row_idx in args.rows:
        if row_idx < 0:
            row_idx += len(df)
        if not (0 <= row_idx < len(df)):
            print(f"[eval] skip out-of-range row {row_idx} (dataset has {len(df)} rows)")
            continue
        row = df.iloc[row_idx]
        raw_prompt = list(row["prompt"])
        extra_info = dict(row["extra_info"])
        ref = extra_info["ref_image"]
        print(f"\n===== case {row_idx}: {Path(ref).name} ({str(extra_info.get('task', ''))[:40]}...)")

        loop = ViCoAgentLoop(
            trainer_config=DictConfigWrap(config=cfg),
            server_manager=None,
            tokenizer=tokenizer,
            processor=processor,
            dataset_cls=RLHFDataset,
            data_config=DictConfigWrap(config=data_cfg),
        )
        llm = OpenAICompatServerManager(loop, args.base_url, args.model_name, api_key=args.api_key)
        loop.server_manager = llm
        out = await loop.run(
            {"temperature": 0.0, "top_p": 1.0},
            raw_prompt=raw_prompt,
            extra_info=extra_info,
            index=row_idx,
            agent_name="vico_agent",
        )
        bd = out.extra_fields["reward_breakdown"]
        sims = out.extra_fields.get("vico_sims") or []
        last = out.extra_fields.get("vico_last_sim")
        rec = {
            "case": row_idx,
            "ref": Path(ref).name,
            "ref_path": ref,
            "reward": round(out.reward_score, 4),
            "format": round(bd["format"], 3),
            "sim": round(bd["sim"], 4),
            "emb": round(sims[-1]["emb_rescaled"], 3) if sims else None,
            "ssim": round(sims[-1]["ssim"], 3) if sims else None,
            "rounds": out.extra_fields["vico_rounds"],
            "code_turns": out.extra_fields["vico_code_turns"],
            "failed_rounds": out.extra_fields["vico_failed_rounds"],
            "finish": out.extra_fields["vico_finish_reason"],
            "work_dir": out.extra_fields["work_dir"],
        }
        print(f"  reward={rec['reward']} sim={rec['sim']} (emb {rec['emb']} ssim {rec['ssim']}) "
              f"rounds={rec['rounds']} code={rec['code_turns']} fail={rec['failed_rounds']} finish={rec['finish']}")
        results.append(rec)

    # copy the reference and final render for each case for visual inspection
    if results:
        import shutil

        val_dir = Path(args.images_dir)
        val_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            case_dir = Path(r["work_dir"])
            shutil.copyfile(r["ref_path"], val_dir / f"case{r['case']:02d}_reference.png")
            renders = sorted(case_dir.glob("render_round_*.png"))
            if renders:
                shutil.copyfile(renders[-1], val_dir / f"case{r['case']:02d}_render.png")

    rews = [r["reward"] for r in results]
    sims = [r["sim"] for r in results if r["sim"] is not None]
    zero = sum(1 for r in results if r["reward"] == 0)
    print(f"\n===== summary over {len(results)} cases")
    if rews:
        print(f"reward: mean={sum(rews)/len(rews):.4f} max={max(rews):.4f} zero_reward_cases={zero}")
    if sims:
        print(f"sim(last success): mean={sum(sims)/len(sims):.4f} max={max(sims):.4f}")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved:", out_path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate a ViCo RL checkpoint via an OpenAI-compatible endpoint.")
    ap.add_argument("--parquet", default=str(ROOT / "data" / "rl" / "vico_val.parquet"))
    ap.add_argument("--rows", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Local model/tokenizer path.")
    ap.add_argument("--model-name", default="vico-rl", help="Model name served by the endpoint.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8999/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--images-dir", default=str(ROOT / "outputs" / "rl_eval"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl_eval_results.json"))
    return ap


if __name__ == "__main__":
    asyncio.run(main(build_parser().parse_args()))
